"""Tests for mem.app.explain (torch-free)."""
import json
import re

import numpy as np
import pytest

from mem.app.explain import (MORPHOLOGY_CHECKLIST, ExplainError, TrackRecord, band_of, explain_call, fmt_prob,
                             render_html_report, summarize_image)
from mem.app.review_assistant import ReviewPolicy, build_report, make_call

NAMES = ["lymphocyte", "myelocyte", "promyelocyte"]


def _track():
    # 10 'myelocyte' suggestions at 0.95 (8 right, 2 actually promyelocyte), 5 lymphocyte at 0.99 (all right)
    probs, labels = [], []
    for i in range(10):
        probs.append([0.02, 0.95, 0.03]); labels.append(1 if i < 8 else 2)
    for _ in range(5):
        probs.append([0.99, 0.005, 0.005]); labels.append(0)
    return TrackRecord.build(np.array(probs), np.array(labels), NAMES, run_id="r", checkpoint_sha256="abc",
                             temperature=1.2, source="val")


def test_track_record_counts():
    t = _track()
    m = t.by_pred["myelocyte"]
    assert m["n_suggested"] == 10 and m["precision"] == pytest.approx(0.8)
    assert m["when_wrong_actually"][0] == {"label": "promyelocyte", "n": 2, "share_of_suggestions": 0.2}
    band = m["by_confidence"][band_of(0.95)]
    assert band["n"] == 10 and band["accuracy"] == pytest.approx(0.8)
    assert t.by_pred["promyelocyte"]["n_suggested"] == 0 and t.by_pred["promyelocyte"]["precision"] is None
    assert t.by_pred["promyelocyte"]["recall"] == 0.0


def test_track_record_roundtrip_and_checkpoint_guard(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps(_track().to_json()))
    assert TrackRecord.load(p, expect_checkpoint_sha256="abc").by_pred["myelocyte"]["n_suggested"] == 10
    with pytest.raises(ExplainError):
        TrackRecord.load(p, expect_checkpoint_sha256="other")


def test_band_edges():
    assert band_of(0.0) == 0 and band_of(0.97) == 4 and band_of(1.0) == 4 and band_of(0.969) == 3


def _call(probs, neighbours=()):
    pol = ReviewPolicy(min_top1_prob=0.97, min_margin=0.0, min_det_conf=0.5, min_reference_similarity=0.9)
    return make_call(0, (0, 0, 10, 10), 0.9, np.array(probs), NAMES, pol, neighbours)


def test_explain_uses_track_record_and_never_claims_certainty():
    c = _call([0.02, 0.95, 0.03], neighbours=(("a", "myelocyte", 0.95), ("b", "promyelocyte", 0.93)))
    x = explain_call(c, _track(), min_band_n=5)
    s = x["plain_language"]
    assert "correct in 80 % of 10 cells" in s
    assert "most often a promyelocyte" in s
    assert "1 of the 2 most similar training cells is labelled" in s
    assert "Needs your review because confidence 0.95 is below the 0.97" in s and c.needs_review
    assert not re.search(r"\b(diagnos|definitely|certain(ly)?|confirms?)\b", s, re.I)
    assert x["check_for_suggestion"] == list(MORPHOLOGY_CHECKLIST["myelocyte"])
    assert x["check_for_main_alternative"]["label"] == "promyelocyte"


def test_explain_small_band_falls_back_to_overall():
    x = explain_call(_call([0.02, 0.95, 0.03]), _track(), min_band_n=50)
    assert "Too few validation cells (10)" in x["plain_language"]


def test_explain_without_track_record_still_works():
    x = explain_call(_call([0.99, 0.005, 0.005]), None)
    assert "Confident suggestion; please still confirm" in x["plain_language"]
    assert "track_record" not in x


def test_unknown_class_in_track_record_fails_closed():
    t = _track()
    with pytest.raises(ExplainError):
        t.lookup("basophil", 0.9)


def test_checklist_covers_all_mll23_classes():
    mll23 = {"basophil", "eosinophil", "hairy_cell", "lymphocyte", "lymphocyte_large_granular",
             "lymphocyte_neoplastic", "lymphocyte_reactive", "metamyelocyte", "monocyte", "myeloblast",
             "myelocyte", "neutrophil_band", "neutrophil_segmented", "normoblast", "plasma_cell",
             "promyelocyte", "promyelocyte_atypical", "smudge_cell"}
    assert set(MORPHOLOGY_CHECKLIST) == mll23
    assert all(len(v) >= 2 for v in MORPHOLOGY_CHECKLIST.values())


def test_summary_mentions_review_and_small_counts():
    calls = [_call([0.99, 0.005, 0.005]), _call([0.3, 0.4, 0.3])]
    s = summarize_image(calls)
    assert "2 white cell(s) detected" in s and "1 sent to your review" in s and "statistically imprecise" in s
    assert "No white cells" in summarize_image([])


def test_html_report_escapes_and_marks_decisions():
    calls = [_call([0.02, 0.95, 0.03]), _call([0.99, 0.005, 0.005])]
    pol = ReviewPolicy(min_top1_prob=0.97, min_margin=0.0)
    rep = build_report(calls, image_sha256="f" * 64, provenance={"x": "<script>"}, policy=pol)
    xs = [explain_call(c, _track(), min_band_n=5) for c in calls]
    h = render_html_report(rep, xs, summary="s <b>", reviewer_decisions={"0": "promyelocyte", "1": None})
    assert "<script>" not in h and "&lt;script&gt;" in h and "s &lt;b&gt;" in h
    assert "changed to promyelocyte" in h and "<b>pending</b>" in h
    assert "Research Use Only" in h


def test_probabilities_never_printed_as_certainty():
    assert fmt_prob(0.9999) == "above 0.99" and fmt_prob(0.001) == "below 0.01" and fmt_prob(0.5) == "0.50"
    x = explain_call(_call([0.999, 0.0005, 0.0005]), None)
    assert "1.00" not in x["plain_language"] and "0.00" not in x["plain_language"]
    assert "above 0.99" in x["plain_language"]


def test_humanized_reasons_cover_all_codes():
    from mem.app.explain import humanize_reason
    assert "always checked by a person" in humanize_reason("always_review_class: myeloblast is always shown")
    assert "unlike the training cells" in humanize_reason("unfamiliar_appearance: closest reference cell similarity 0.88 < 0.91 (x)")
    assert "detector was unsure" in humanize_reason("weak_detection: detector confidence 0.30 < 0.50")
    assert "nearly as likely" in humanize_reason("close_alternative: b at 0.40 vs a at 0.45")


def test_html_report_with_case_sections():
    from mem.app.case_analysis import build_case_analysis
    calls = [_call([0.02, 0.95, 0.03])]
    rep = build_report(calls, image_sha256="a" * 64, provenance={}, policy=ReviewPolicy())
    case = build_case_analysis(calls, None, None, None)
    h = render_html_report(rep, [explain_call(c, None) for c in calls], summary="s", case=case)
    assert "Screening findings" in h and "Branch A" in h and "Branch C" in h and "Branch B" in h
