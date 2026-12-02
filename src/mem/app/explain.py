"""Evidence-backed explanations for the smear review assistant (Research Use Only).

Every explanation shown to a reviewer is built from one of three sources, and says which:
1. **Track record** (`TrackRecord`): what happened on *validation* cells when this model made the
   same suggestion at a similar confidence: how often it was right, and what the cell really was
   when it was wrong. Built from the run's own val outputs with its val-fitted temperature, tied to
   the checkpoint hash. Val also selected the checkpoint and thresholds, so these rates are mildly
   optimistic; the locked-test summary (`TEST_SUMMARY`) is shown alongside.
2. **Model output for this cell**: calibrated probabilities, runner-ups, nearest training cells.
3. **Reference morphology text** (`MORPHOLOGY_CHECKLIST`): standard descriptions of what to verify
   for each class. AI-drafted, pending pathologist sign-off; it is a checklist for the reviewer, not
   the model's reasoning. The model has no access to these features.

Wording rules: never state a diagnosis or certainty; always say "suggested", give the evidence
and the uncertainty, and leave the decision to the reviewer. Pure NumPy/stdlib, unit-tested.
"""
from __future__ import annotations

import base64
import html
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CONF_BANDS: Tuple[Tuple[float, float], ...] = ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.97), (0.97, 1.0001))

# Locked internal test of the selected model (EfficientNet-B0 s42), evaluated once on 2026-11-17
# (docs/evidence/final_results_layer11.md). Shown as context, never used to tune anything.
TEST_SUMMARY = {
    "model": "mll23_efficientnet_b0_s42",
    "n_test_cells": 6252,
    "balanced_accuracy": "0.836 [0.821, 0.850]",
    "accuracy": "0.945",
    "review_fraction": "22.7 %",
    "error_among_confident": "0.54 %",
    "errors_routed_to_review": "92.5 %",
    "scope": "single-cell MLL23 images, image-level split (no patient ids); not external validation",
}

CHECKLIST_STATUS = "AI-drafted reference text, pending pathologist sign-off; verify against your laboratory's criteria."

MORPHOLOGY_CHECKLIST: Dict[str, Tuple[str, ...]] = {
    "basophil": ("Large dark purple-black granules that often obscure the nucleus",
                 "Nucleus usually segmented or bilobed beneath the granules"),
    "eosinophil": ("Cytoplasm packed with large, uniform orange-red granules",
                   "Nucleus usually bilobed"),
    "hairy_cell": ("Medium-sized lymphoid cell with moderate pale blue-grey cytoplasm",
                   "Fine irregular hair-like cytoplasmic projections around the border",
                   "Oval or bean-shaped nucleus with loose chromatin"),
    "lymphocyte": ("Small round cell with high nuclear-to-cytoplasmic ratio",
                   "Round dense nucleus with clumped chromatin",
                   "Scant pale-blue cytoplasm, no or few granules"),
    "lymphocyte_large_granular": ("Larger lymphocyte with more abundant pale cytoplasm",
                                  "A few distinct azurophilic (reddish-purple) granules in the cytoplasm"),
    "lymphocyte_neoplastic": ("Atypical lymphoid cell: irregular, cleaved or notched nuclear contour, or abnormal chromatin",
                              "Compare size and features with the normal lymphocytes on the same smear",
                              "Interpretation depends on clinical context and ancillary tests"),
    "lymphocyte_reactive": ("Larger lymphocyte with abundant cytoplasm, often deeper blue at the edges",
                            "Cytoplasm may scallop around neighbouring red cells",
                            "Nucleus may be irregular with less condensed chromatin"),
    "metamyelocyte": ("Indented, kidney-shaped nucleus (indentation less than half the nuclear width)",
                      "Condensed chromatin, no nucleoli",
                      "Pinkish cytoplasm with fine secondary granules"),
    "monocyte": ("Large cell with folded, kidney-shaped or irregular nucleus and lacy chromatin",
                 "Abundant grey-blue cytoplasm, may contain vacuoles and fine granules"),
    "myeloblast": ("Large cell with high nuclear-to-cytoplasmic ratio",
                   "Fine, open chromatin with one or more visible nucleoli",
                   "Scant basophilic cytoplasm with few or no granules; look for Auer rods"),
    "myelocyte": ("Round or oval, often eccentric nucleus without indentation; nucleoli usually not visible",
                  "Cytoplasm with secondary granules; a perinuclear clear zone may be seen"),
    "neutrophil_band": ("Curved or U-shaped nucleus of fairly even width, not divided into lobes",
                        "Pale pink cytoplasm with fine granules",
                        "Band vs segmented criteria vary between laboratories"),
    "neutrophil_segmented": ("Nucleus with 2–5 lobes joined by thin chromatin strands",
                             "Pale pink cytoplasm with fine granules"),
    "normoblast": ("Nucleated red cell: small, round, very dense nucleus",
                   "Cytoplasm from blue to pink-orange depending on maturity, no granules"),
    "plasma_cell": ("Eccentric round nucleus with coarse, clumped ('clock-face') chromatin",
                    "Abundant deep-blue cytoplasm with a pale zone next to the nucleus"),
    "promyelocyte": ("Large cell with round or oval nucleus; nucleoli may be visible",
                     "Basophilic cytoplasm with many coarse azurophilic (primary) granules"),
    "promyelocyte_atypical": ("Heavy azurophilic granulation (or a hypogranular variant)",
                              "Nucleus often bilobed or kidney-shaped; look for Auer rods, possibly in bundles",
                              "Morphology alone cannot establish the underlying genetic diagnosis"),
    "smudge_cell": ("Ruptured cell: smeared nuclear material without intact cytoplasm or cell border",
                    "An artefact of smear preparation, not a cell type to count in the differential"),
}


class ExplainError(RuntimeError):
    """Explanation evidence is missing or does not match the model in use (fail closed)."""


def band_of(p: float) -> int:
    for i, (lo, hi) in enumerate(CONF_BANDS):
        if lo <= p < hi:
            return i
    return len(CONF_BANDS) - 1


def band_label(i: int) -> str:
    lo, hi = CONF_BANDS[i]
    return f"{lo:.2f}–{min(hi, 1.0):.2f}"


@dataclass(frozen=True)
class TrackRecord:
    """Validation track record of one classifier checkpoint."""
    run_id: str
    checkpoint_sha256: str
    temperature: float
    names: Tuple[str, ...]
    by_pred: Dict[str, Dict[str, Any]]
    n_cells: int
    source: str

    @classmethod
    def build(cls, probs: np.ndarray, labels: np.ndarray, names: Sequence[str], *, run_id: str,
              checkpoint_sha256: str, temperature: float, source: str) -> "TrackRecord":
        probs, labels = np.asarray(probs, dtype=np.float64), np.asarray(labels, dtype=int)
        if probs.ndim != 2 or probs.shape != (len(labels), len(names)):
            raise ExplainError("probs/labels/names do not align")
        pred, conf = probs.argmax(1), probs.max(1)
        by_pred: Dict[str, Dict[str, Any]] = {}
        for k, n in enumerate(names):
            m = pred == k
            row: Dict[str, Any] = {"n_suggested": int(m.sum()), "n_true": int((labels == k).sum()),
                                   "recall": float((pred[labels == k] == k).mean()) if (labels == k).any() else None,
                                   "precision": float((labels[m] == k).mean()) if m.any() else None}
            wrong = labels[m & (labels != k)]
            vals, cnts = np.unique(wrong, return_counts=True)
            row["when_wrong_actually"] = [{"label": names[int(v)], "n": int(c),
                                           "share_of_suggestions": float(c / m.sum())}
                                          for v, c in sorted(zip(vals, cnts), key=lambda t: -t[1])[:3]]
            bands = []
            for b in range(len(CONF_BANDS)):
                mb = m & np.array([band_of(c) == b for c in conf])
                bands.append({"band": band_label(b), "n": int(mb.sum()),
                              "accuracy": float((labels[mb] == k).mean()) if mb.any() else None})
            row["by_confidence"] = bands
            by_pred[n] = row
        return cls(run_id, checkpoint_sha256, float(temperature), tuple(names), by_pred, int(len(labels)), source)

    def to_json(self) -> Dict[str, Any]:
        return {"run_id": self.run_id, "checkpoint_sha256": self.checkpoint_sha256,
                "temperature": self.temperature, "names": list(self.names), "n_cells": self.n_cells,
                "source": self.source, "conf_bands": [band_label(i) for i in range(len(CONF_BANDS))],
                "by_pred": self.by_pred}

    @classmethod
    def load(cls, path: Path, *, expect_checkpoint_sha256: Optional[str] = None) -> "TrackRecord":
        d = json.loads(Path(path).read_text())
        if expect_checkpoint_sha256 and d["checkpoint_sha256"] != expect_checkpoint_sha256:
            raise ExplainError("track record was built from a different checkpoint than the one in use")
        return cls(d["run_id"], d["checkpoint_sha256"], float(d["temperature"]), tuple(d["names"]),
                   d["by_pred"], int(d["n_cells"]), d["source"])

    def lookup(self, label: str, prob: float) -> Dict[str, Any]:
        row = self.by_pred.get(label)
        if row is None:
            raise ExplainError(f"no track record for class {label!r}")
        b = row["by_confidence"][band_of(prob)]
        return {"band": b["band"], "n_band": b["n"], "accuracy_band": b["accuracy"],
                "n_suggested": row["n_suggested"], "precision": row["precision"], "recall": row["recall"],
                "when_wrong_actually": row["when_wrong_actually"]}


def fmt_prob(p: float) -> str:
    """Never print a probability as 1.00 or 0.00: a model output is not certainty."""
    if p >= 0.995:
        return "above 0.99"
    if p < 0.005:
        return "below 0.01"
    return f"{p:.2f}"


def humanize_reason(reason: str) -> str:
    """Turn a machine review reason ('code: detail') into a sentence for the reviewer."""
    code, _, detail = reason.partition(":")
    detail = detail.strip()
    nums = re.findall(r"\d+\.\d+", detail)
    if code == "low_confidence" and len(nums) >= 2:
        return f"confidence {nums[0]} is below the {nums[1]} required for a confident suggestion"
    if code == "close_alternative":
        return f"a second class is nearly as likely ({detail.replace('_', ' ')})"
    if code == "weak_detection" and len(nums) >= 2:
        return f"the detector was unsure this is a white cell (confidence {nums[0]}, needs {nums[1]})"
    if code == "always_review_class":
        return "this class is always checked by a person, whatever the model's confidence"
    if code == "neighbours_disagree":
        return "the most similar training cells mostly carry a different label (" + detail.replace('_', ' ') + ")"
    if code == "unfamiliar_appearance" and nums:
        return (f"the cell looks unlike the training cells (closest similarity {nums[0]}), "
                "so the suggestion is less trustworthy than its confidence suggests")
    return reason.replace("_", " ")


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100 * x:.0f} %"


def explain_call(call: Any, track: Optional[TrackRecord], min_band_n: int = 20) -> Dict[str, Any]:
    """Structured + plain-language explanation of one CellCall. Never states a diagnosis."""
    alts = [{"label": n, "prob": p} for n, p in call.top3[1:]]
    out: Dict[str, Any] = {
        "suggestion": call.label, "calibrated_probability": call.prob, "alternatives": alts,
        "needs_review": call.needs_review, "review_reasons": list(call.review),
        "nearest_training_cells": [{"id": i, "label": l, "similarity": s} for i, l, s in call.neighbours],
        "check_for_suggestion": list(MORPHOLOGY_CHECKLIST.get(call.label, ())),
        "check_for_main_alternative": ({"label": alts[0]["label"],
                                        "features": list(MORPHOLOGY_CHECKLIST.get(alts[0]["label"], ()))}
                                       if alts else None),
        "checklist_status": CHECKLIST_STATUS,
    }
    lines = [f"Suggested: {call.label.replace('_', ' ')} (calibrated probability {fmt_prob(call.prob)})."]
    if alts:
        lines.append("Next most likely: " + ", ".join(f"{a['label'].replace('_', ' ')} ({fmt_prob(a['prob'])})" for a in alts) + ".")
    if track is not None:
        t = track.lookup(call.label, call.prob)
        out["track_record"] = t
        if t["n_band"] >= min_band_n and t["accuracy_band"] is not None:
            lines.append(f"On validation cells where this model suggested {call.label.replace('_', ' ')} with confidence "
                         f"{t['band']}, it was correct in {_pct(t['accuracy_band'])} of {t['n_band']} cells.")
        else:
            lines.append(f"Too few validation cells ({t['n_band']}) in this confidence band for a reliable track record; "
                         f"over all confidences this suggestion was correct in {_pct(t['precision'])} of {t['n_suggested']} cells.")
        if t["when_wrong_actually"]:
            w = t["when_wrong_actually"][0]
            lines.append(f"When this suggestion was wrong on validation, the cell was most often a "
                         f"{w['label'].replace('_', ' ')} ({w['n']} of {t['n_suggested']} suggestions).")
    if call.neighbours:
        labs = [l for _, l, _ in call.neighbours]
        agree = sum(l == call.label for l in labs)
        lines.append(f"{agree} of the {len(labs)} most similar training cells {'is' if agree == 1 else 'are'} labelled {call.label.replace('_', ' ')} "
                     f"(highest similarity {max(s for *_, s in call.neighbours):.2f}).")
    if call.needs_review:
        lines.append("Needs your review because " + "; and ".join(humanize_reason(r) for r in call.review) + ".")
    else:
        lines.append("Confident suggestion; please still confirm or change it.")
    out["plain_language"] = " ".join(lines)
    return out


def summarize_image(calls: Sequence[Any]) -> str:
    n = len(calls)
    if n == 0:
        return "No white cells were detected in this field. Check focus and field choice; the assistant cannot help here."
    rev = [c for c in calls if c.needs_review]
    unfamiliar = sum(any(r.startswith("unfamiliar_appearance") for r in c.review) for c in calls)
    counts: Dict[str, int] = {}
    for c in calls:
        counts[c.label] = counts.get(c.label, 0) + 1
    top = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:4])
    s = (f"{n} white cell(s) detected. {n - len(rev)} confident suggestion(s), {len(rev)} sent to your review. "
         f"Suggested labels (before your review): {top}.")
    if unfamiliar:
        s += f" {unfamiliar} cell(s) look unlike any training cell; treat their suggestions with extra caution."
    if n < 100:
        s += f" A differential from {n} cells is statistically imprecise; review more fields before drawing conclusions."
    return s + " These are suggestions; the reviewer decides every label."


def _img_tag(png_bytes: Optional[bytes], width: int) -> str:
    if not png_bytes:
        return ""
    return f'<img src="data:image/png;base64,{base64.b64encode(png_bytes).decode()}" width="{width}">'


def _rare_summary_html(rs: Optional[Dict[str, Any]]) -> str:
    e = html.escape
    if not rs or rs.get("threshold_knn5_similarity") is None:
        return "<p><small>No validation-selected threshold configured.</small></p>"
    return (f"<p><b>{rs['n_flagged']} of {rs['n_scored']} cells flagged as candidate rare / morphologically unusual</b> "
            f"(threshold kNN-5 similarity &lt; {rs['threshold_knn5_similarity']}; {e(rs['threshold_provenance'])}). "
            f"Most unusual first: cells {', '.join(map(str, rs['ranked_most_unusual']))}. "
            f"<small>Aggregation: {e(rs['aggregation'])}. Wording: {e(rs['wording'])}.</small></p>")


def _case_html(case: Dict[str, Any], map_png: Optional[bytes]) -> str:
    e = html.escape
    f = case["findings"]
    colour = {"candidate_abnormal_cells": "#fde2e1;border-color:#c0392b", "none_seen": "#e8f5e9;border-color:#2e7d32"}.get(
        f["flag"], "#eee;border-color:#999")
    frows = "".join(f"<tr><td>{e(r['description'])}</td><td>{r['n_cells']}</td><td>{r['percent']} %</td>"
                    f"<td>{r['ci95_percent'][0]}–{r['ci95_percent'][1]} %</td><td>{'candidate abnormal' if r['suspicious'] else 'supportive finding'}</td>"
                    f"<td>{', '.join(map(str, r['cell_indices']))}</td></tr>" for r in f["findings"])
    d = case["diversity"]
    topo = d.get("topology")
    topo_s = (", ".join(f"{k.replace('_', ' ')} {v:.3f}" for k, v in topo.items()) if topo else "not computed")
    rrows = "".join(f"<tr><td>{r['cell_index']}</td><td>{'' if r['knn5_similarity'] is None else r['knn5_similarity']}</td>"
                    f"<td>{'n/a' if r['atypicality_percentile'] is None else str(r['atypicality_percentile']) + ' %'}</td></tr>"
                    for r in case["rare_cell"])
    brows = "".join(f"<li><b>{e(b['label'])}</b>: " + " → ".join(
        f"{e(h['to'])} <small>({e(h['edge'])}; {e(h['association_type'])}; {e(h['review_status'])})</small>" for h in b["path"])
        + f"<br><small>{e(b['disclaimer'])}</small></li>" for b in case["biology_context"])
    return f"""<div style="background:{colour};border:2px solid;padding:10px;margin:12px 0">
<h3 style="margin:0 0 6px 0">Screening findings</h3><p><b>{e(f['statement'])}</b></p><p><small>{e(f['status'])} {e(f.get('label_note', ''))} {e(f['blast_note'])}</small></p>
{('<table><tr><th>Finding</th><th>Cells</th><th>%</th><th>95 % CI</th><th>Category</th><th>Cells #</th></tr>' + frows + '</table>') if frows else ''}</div>
<h3>Population morphology: MTDI components (MEM Branch A)</h3><p><small>{e(d.get('measure_name', ''))}</small><br>{d['n_cells']} cell(s), {d['n_cell_types']} suggested cell type(s); Shannon entropy {d['shannon_entropy']} (max {d['max_entropy_for_types']} for this many types). Method: {e(d['method'])}. Embedding dispersion: {d.get('embedding_dispersion', 'n/a')}. Topology: {e(topo_s)}. <small>{e(d['topology_note'])} {e(d.get('caution', ''))}</small></p>
<h3>Rare-cell screening (MEM Branch C)</h3><p><small>Atypicality = share of validation cells that look more typical than this cell (kNN-5 similarity to training cells; Layer 09's best detector). High values mean unusual-looking cells worth a closer look; they are not a diagnosis.</small></p>
{_rare_summary_html(case.get('rare_cell_summary'))}
<table><tr><th>Cell</th><th>kNN-5 similarity</th><th>Atypicality percentile</th></tr>{rrows}</table>
<h3>Biology-prior context (MEM Branch B)</h3>{('<ul>' + brows + '</ul>') if brows else '<p>No suggested cell type has curated literature context in the Layer 10 graph.</p>'}
{('<h3>Embedding map</h3>' + _img_tag(map_png, 620)) if map_png else ''}"""


def render_html_report(report: Dict[str, Any], explanations: Sequence[Dict[str, Any]], *,
                       summary: str, annotated_png: Optional[bytes] = None,
                       crops_png: Optional[Sequence[Optional[bytes]]] = None,
                       reviewer_decisions: Optional[Dict[str, Optional[str]]] = None,
                       case: Optional[Dict[str, Any]] = None, embedding_map_png: Optional[bytes] = None) -> str:
    """Self-contained, printable HTML review record. All text is escaped."""
    e = html.escape
    dec = reviewer_decisions or {}
    rows = []
    for i, x in enumerate(explanations):
        d = dec.get(str(i))
        status = ("<b>pending</b>" if d is None else
                  ("confirmed" if d == x["suggestion"] else f"<b>changed to {e(d)}</b>"))
        crop = _img_tag(crops_png[i] if crops_png and i < len(crops_png) else None, 120)
        checks = (f"<b>Check if {e(x['suggestion'])}:</b><ul>" + "".join(f"<li>{e(c)}</li>" for c in x["check_for_suggestion"]) + "</ul>")
        alt = x.get("check_for_main_alternative")
        if alt and alt["features"]:
            checks += (f"<b>Check if {e(alt['label'])} (main alternative):</b><ul>"
                       + "".join(f"<li>{e(c)}</li>" for c in alt["features"]) + "</ul>")
        rows.append(f"<tr><td>{i}</td><td>{crop}</td><td><b>{e(x['suggestion'])}</b> ({fmt_prob(x['calibrated_probability'])})"
                    f"{'<br><span class=r>needs review</span>' if x['needs_review'] else ''}</td>"
                    f"<td>{e(x['plain_language'])}<br>{checks}</td><td>{status}</td></tr>")
    diff = report.get("differential_provisional", {}).get("by_label", [])
    drows = "".join(f"<tr><td>{e(r['label'])}</td><td>{r['confident']}</td><td>{r['needs_review']}</td>"
                    f"<td>{r['percent_of_detected']}</td></tr>" for r in diff)
    lims = "".join(f"<li>{e(l)}</li>" for l in report.get("known_limitations", []))
    ts = "".join(f"<li>{e(k.replace('_', ' '))}: {e(str(v))}</li>" for k, v in TEST_SUMMARY.items())
    prov = e(json.dumps(report.get("provenance", {}), indent=1))
    case_html = _case_html(case, embedding_map_png) if case else ""
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>MEM review record {e(report.get('image_sha256', '')[:12])}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#222}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:6px;vertical-align:top;font-size:13px}}.ruo{{background:#fff3cd;border:1px solid #e0b000;padding:10px}}
.r{{color:#b45309;font-weight:600}}pre{{font-size:11px;white-space:pre-wrap}}</style></head><body>
<div class="ruo"><b>{e(report.get('disclaimer', 'Research Use Only.'))}</b></div>
<h2>Smear field review record</h2><p>Image SHA-256: <code>{e(report.get('image_sha256', ''))}</code><br>Generated: {datetime.now(timezone.utc).isoformat()}</p>
<p>{e(summary)}</p>{case_html}{_img_tag(annotated_png, 520)}
<h3>Provisional differential (before review)</h3><table><tr><th>Suggested label</th><th>Confident</th><th>Needs review</th><th>% of detected</th></tr>{drows}</table>
<h3>Cell-by-cell explanations</h3><table><tr><th>#</th><th>Cell</th><th>Suggestion</th><th>Evidence and what to check</th><th>Reviewer</th></tr>{''.join(rows)}</table>
<p><i>Morphology checklists: {e(CHECKLIST_STATUS)} Track records come from validation cells of the same checkpoint.</i></p>
<h3>How this model performed on its locked internal test</h3><ul>{ts}</ul>
<h3>Known limitations</h3><ul>{lims}</ul>
<h3>Provenance</h3><pre>{prov}</pre></body></html>"""
