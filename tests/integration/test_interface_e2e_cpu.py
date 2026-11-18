"""Output contract §7: CPU synthetic end-to-end test of the interface path (Research Use Only).

Runs the real `SmearReviewPipeline.analyse` code path (decode -> detect -> square crop ->
classify -> calls -> report) with stand-in detector and classifier functions, then the case
analysis, explanations, printable HTML report, run bundle (§4) and its integrity check. No torch,
no weights, no network: it proves the wiring, not model quality.
"""
import io
import json
import zipfile

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image, ImageDraw  # noqa: E402

from mem.app.case_analysis import build_case_analysis, load_kg  # noqa: E402
from mem.app.explain import explain_call, render_html_report, summarize_image  # noqa: E402
from mem.app.review_assistant import ReferenceIndex, ReviewPolicy, SmearReviewPipeline  # noqa: E402
from mem.app.run_artifacts import RunBundleError, build_bundle, verify_bundle, zip_bundle  # noqa: E402

NAMES = ["lymphocyte", "myeloblast", "neutrophil_segmented", "promyelocyte_atypical"]
BLAST_RGB, NORMAL_RGB = (60, 60, 200), (200, 80, 120)


def _scene(n_cols=6, n_rows=5, blast_every=10 / 3):
    """Field image with cells drawn on a grid; returns PNG bytes, boxes and the true blast set."""
    img = Image.new("RGB", (100 * n_cols + 40, 100 * n_rows + 40), (235, 225, 225))
    d = ImageDraw.Draw(img)
    boxes, blasts = [], set()
    for k in range(n_cols * n_rows):
        x, y = 40 + 100 * (k % n_cols), 40 + 100 * (k // n_cols)
        is_blast = int(k / blast_every) != int((k + 1) / blast_every)  # 9 of 30 spread over the grid
        d.ellipse([x, y, x + 60, y + 60], fill=BLAST_RGB if is_blast else NORMAL_RGB)
        boxes.append([float(x), float(y), float(x + 60), float(y + 60)])
        if is_blast:
            blasts.add(k)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), boxes, blasts


def _pipeline(boxes):
    """Real pipeline object with stand-in models (bypasses __init__, which loads weights)."""
    p = object.__new__(SmearReviewPipeline)
    p.policy = ReviewPolicy(min_top1_prob=0.9, min_margin=0.0)
    p.crop_margin, p.names, p.n_neighbours = 0.67, list(NAMES), 5
    p.provenance = {"classifier_checkpoint_sha256": "synthetic", "classifier_run_id": "synthetic_e2e",
                    "classes": list(NAMES), "crop_margin": 0.67}
    rng = np.random.default_rng(0)
    ref = np.vstack([np.r_[np.array(BLAST_RGB) / 255, rng.normal(0, 0.01, 5)] for _ in range(20)]
                    + [np.r_[np.array(NORMAL_RGB) / 255, rng.normal(0, 0.01, 5)] for _ in range(20)])
    p.reference = ReferenceIndex(ref, [1] * 20 + [0] * 20, [f"ref{i}" for i in range(40)], NAMES)
    p.detect = lambda img: [(b, 0.9) for b in boxes]

    def classify(images, return_embeddings=False):
        probs, embs = [], []
        for im in images:
            a = np.asarray(im.convert("RGB"), dtype=float)
            centre = a[a.shape[0] // 3: 2 * a.shape[0] // 3, a.shape[1] // 3: 2 * a.shape[1] // 3].reshape(-1, 3).mean(0)
            blast = centre[2] > centre[0]
            probs.append([0.02, 0.95, 0.02, 0.01] if blast else [0.95, 0.02, 0.02, 0.01])
            embs.append(np.r_[centre / 255, np.zeros(5)])
        probs = np.array(probs)
        return (probs, np.array(embs, dtype=np.float32)) if return_embeddings else probs
    p.classify = classify
    return p


def _run(raw, boxes, tmp_path):
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    pipe = _pipeline(boxes)
    report, calls = pipe.analyse(raw)
    kg = load_kg(root / "configs/knowledge_graph/nodes.csv", root / "configs/knowledge_graph/edges.csv")
    case = build_case_analysis(calls, pipe.last_embeddings, np.linspace(0.8, 1.0, 1001), kg)
    expl = [explain_call(c, None) for c in calls]
    summary = summarize_image(calls)
    html_doc = render_html_report(report, expl, summary=summary, case=case)
    files = build_bundle(report=report, case=case, embeddings=pipe.last_embeddings,
                         config={"synthetic": True, "review_policy": report["review_policy"]}, explanations=expl)
    return report, calls, case, html_doc, files


def test_end_to_end_cpu_synthetic_field(tmp_path):
    raw, boxes, blasts = _scene()
    report, calls, case, html_doc, files = _run(raw, boxes, tmp_path)

    # detection -> crop -> classification wiring: every drawn blast, and only those, is suggested as a blast
    assert len(calls) == 30
    assert {c.cell_index for c in calls if c.label == "myeloblast"} == blasts and len(blasts) == 9
    assert report["image_sha256"] and report["differential_provisional"]["n_cells"] == 30
    assert all(c.neighbours for c in calls)  # reference index queried with the cell embedding

    # case level: 9/30 = 30 % >= threshold with >= 25 cells -> case flag, with honest status text
    f = case["findings"]
    assert f["flag"] == "candidate_abnormal_cells" and f["suspicious_fraction"] == pytest.approx(0.3)
    assert "not a leukaemia diagnosis" in f["status"]
    for banned in ("leukaemia-suspicious", "mrd-positive", "mrd-negative"):
        assert banned not in (f["statement"] + html_doc).lower()
    assert case["diversity"]["n_cells"] == 30 and case["rare_cell_summary"]["n_scored"] == 30
    json.dumps(case)

    # printable report carries the disclaimer, the case statement and the label note
    assert "Research Use Only" in html_doc and "Candidate abnormal cells" in html_doc
    assert "not morphological findings" in html_doc

    # §4 bundle: verifies as a zip and as a directory
    z = zip_bundle(files)
    s = verify_bundle(z)
    assert s["ok"] and s["n_cells"] == 30 and s["embedding_dim"] == 8
    d = tmp_path / "bundle"
    d.mkdir()
    for n, b in files.items():
        (d / n).write_bytes(b)
    assert verify_bundle(d)["bundle_sha256"] == s["bundle_sha256"]
    names = set(zipfile.ZipFile(io.BytesIO(z)).namelist())
    assert not any(n.lower().endswith((".png", ".jpg", ".tif")) for n in names)  # source image never stored


@pytest.mark.parametrize("victim", ["report.json", "embeddings.npy", "embedding_index.csv", "inventory.json"])
def test_bundle_tampering_fails_closed(tmp_path, victim):
    raw, boxes, _ = _scene()
    *_, files = _run(raw, boxes, tmp_path)
    bad = dict(files)
    bad[victim] = bad[victim].replace(b"1", b"2", 1) if victim != "embeddings.npy" else bad[victim][:-4] + b"\0\0\0\1"
    with pytest.raises(RunBundleError):
        verify_bundle(zip_bundle(bad))


@pytest.mark.parametrize("field,value", [("created_at", "2000-01-01T00:00:00+00:00"), ("image_sha256", "0" * 64),
                                         ("n_cells", 31), ("note", "edited")])
def test_any_inventory_field_edit_is_detected(tmp_path, field, value):
    raw, boxes, _ = _scene()
    *_, files = _run(raw, boxes, tmp_path)
    inv = json.loads(files["inventory.json"])
    inv[field] = value
    bad = {**files, "inventory.json": json.dumps(inv, indent=1, sort_keys=True).encode()}
    with pytest.raises(RunBundleError, match="inventory altered"):
        verify_bundle(zip_bundle(bad))


def test_bundle_rejects_extra_or_missing_files_and_misaligned_embeddings(tmp_path):
    raw, boxes, _ = _scene()
    report, calls, case, _, files = _run(raw, boxes, tmp_path)
    with pytest.raises(RunBundleError, match="files differ"):
        verify_bundle(zip_bundle({**files, "smear.png": b"x"}))
    with pytest.raises(RunBundleError):
        verify_bundle(zip_bundle({k: v for k, v in files.items() if k != "config.json"}))
    with pytest.raises(RunBundleError, match="does not match"):
        build_bundle(report=report, case=case, embeddings=np.zeros((29, 8)), config={})


def test_empty_field_gives_no_cells_and_a_valid_bundle(tmp_path):
    img = Image.new("RGB", (200, 200), (235, 225, 225))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    report, calls, case, html_doc, files = _run(buf.getvalue(), [], tmp_path)
    assert calls == [] and case["findings"]["flag"] == "no_cells"
    assert verify_bundle(zip_bundle(files))["n_cells"] == 0
