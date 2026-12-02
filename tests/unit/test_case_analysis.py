"""Tests for mem.app.case_analysis (torch-free)."""
import math
from pathlib import Path

import numpy as np
import pytest

from mem.app.case_analysis import (CASE_MIN_CELLS, abnormal_findings, biology_context, case_flag, diversity, load_kg, miss_probability,
                                   rare_cell_scores, shannon_entropy, wilson)
from mem.app.review_assistant import ReviewPolicy, make_call

NAMES = ["lymphocyte", "myeloblast", "neutrophil_segmented", "promyelocyte_atypical"]
ROOT = Path(__file__).resolve().parents[2]


def _call(i, probs, neighbours=()):
    pol = ReviewPolicy(min_top1_prob=0.97, min_margin=0.0)
    return make_call(i, (0, 0, 10, 10), 0.9, np.array(probs, dtype=float), NAMES, pol, neighbours)


def test_wilson_known_values():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert wilson(0, 0) == [0.0, 1.0]


def test_miss_probability():
    assert miss_probability(20, 0.05) == pytest.approx(0.95 ** 20)
    assert miss_probability(0, 0.5) == 1.0


NORMAL = [0.9, 0.05, 0.03, 0.02]
BLAST = [0.05, 0.9, 0.03, 0.02]


def test_case_flag_states_and_precedence():
    assert case_flag(0, 0) == "no_cells"
    assert case_flag(CASE_MIN_CELLS - 1, CASE_MIN_CELLS - 1) == "insufficient_cells"  # too few beats any fraction
    assert case_flag(100, 11) == "candidate_abnormal_cells"   # 11 % >= 10.4 %
    assert case_flag(100, 10) == "isolated_findings"          # 10 % < 10.4 %
    assert case_flag(100, 0) == "none_seen"


def test_high_fraction_flags_case_with_ci_and_referral():
    calls = [_call(i, BLAST) for i in range(10)] + [_call(i, NORMAL) for i in range(10, 40)]
    f = abnormal_findings(calls)
    assert f["flag"] == "candidate_abnormal_cells"
    assert "10 of 40 cells suggested as blasts" in f["statement"] and "Expert haematology review" in f["statement"]
    assert f["suspicious_fraction"] == pytest.approx(0.25)
    assert f["blast_percent"] == pytest.approx(25.0)
    assert f["blast_ci95_percent"][0] < 25.0 < f["blast_ci95_percent"][1]
    assert "not a leukaemia diagnosis" in f["status"] and "one laboratory" in f["status"]
    assert "not morphological findings" in f["label_note"]


def test_single_blast_among_many_is_isolated_not_case_flag():
    # Layer 13: 53 of 60 control patients had >= 1 suspicious cell; one cell must not flag the case
    calls = [_call(0, BLAST)] + [_call(i, NORMAL) for i in range(1, 60)]
    f = abnormal_findings(calls)
    assert f["flag"] == "isolated_findings"
    assert "1 of 60 cells suggested as blasts" in f["statement"] and "below the" in f["statement"]


def test_few_cells_lists_cells_but_withholds_case_flag():
    f = abnormal_findings([_call(0, BLAST), _call(1, NORMAL), _call(2, NORMAL)])
    assert f["flag"] == "insufficient_cells"
    assert "1 of 3 cells suggested as blasts" in f["statement"] and f"at least {CASE_MIN_CELLS}" in f["statement"]


def test_no_suspicious_cells_reports_what_could_be_missed():
    calls = [_call(i, NORMAL) for i in range(30)]
    f = abnormal_findings(calls)
    assert f["flag"] == "none_seen"
    assert "does not exclude disease" in f["statement"]
    assert f"{100 * 0.95 ** 30:.0f} %" in f["statement"]


def test_low_probability_blast_is_not_counted_as_finding():
    f = abnormal_findings([_call(0, [0.3, 0.4, 0.2, 0.1])] + [_call(i, NORMAL) for i in range(1, 30)])
    assert f["flag"] == "none_seen"
    row = next(r for r in f["findings"] if r["label"] == "myeloblast") if f["findings"] else None
    assert row is None or row["n_cells"] == 0


def test_no_cells():
    assert abnormal_findings([])["flag"] == "no_cells"


def test_diversity_entropy():
    assert shannon_entropy([5, 5]) == pytest.approx(math.log(2))
    assert shannon_entropy([10]) == 0.0
    calls = [_call(0, [0.9, 0.05, 0.03, 0.02]), _call(1, [0.02, 0.03, 0.9, 0.05])]
    d = diversity(calls)
    assert d["n_cell_types"] == 2 and d["shannon_entropy"] == pytest.approx(round(math.log(2), 3))
    assert "unstable" in d["caution"]


def test_rare_cell_percentile():
    nb_typical = (("a", "lymphocyte", 0.99),) * 5
    nb_odd = (("a", "lymphocyte", 0.80),) * 5
    calls = [_call(0, [0.9, 0.05, 0.03, 0.02], nb_typical), _call(1, [0.9, 0.05, 0.03, 0.02], nb_odd), _call(2, [0.9, 0.05, 0.03, 0.02])]
    ref = np.linspace(0.85, 1.0, 101)
    r = rare_cell_scores(calls, ref)
    assert r[0]["atypicality_percentile"] < 10 and r[1]["atypicality_percentile"] == 100.0
    assert r[2]["atypicality_percentile"] is None


def test_biology_context_from_real_layer10_graph():
    nodes, edges = load_kg(ROOT / "configs/knowledge_graph/nodes.csv", ROOT / "configs/knowledge_graph/edges.csv")
    ctx = biology_context(["promyelocyte_atypical", "lymphocyte"], nodes, edges)
    assert len(ctx) == 1 and ctx[0]["label"] == "promyelocyte_atypical"
    tos = [h["to"] for h in ctx[0]["path"]]
    assert any("PML::RARA" in t for t in tos)
    assert all(h["review_status"] for h in ctx[0]["path"])
    assert "says nothing about the patient's genetics" in ctx[0]["disclaimer"]


def test_embedding_map_png_and_build_case():
    from mem.app.case_analysis import build_case_analysis, embedding_map_png
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(300, 16)); lab = rng.integers(0, 4, 300)
    png = embedding_map_png(ref, lab, NAMES, rng.normal(size=(2, 16)), [0, 1])
    assert png is None or png[:8] == b"\x89PNG\r\n\x1a\n"
    nodes, edges = load_kg(ROOT / "configs/knowledge_graph/nodes.csv", ROOT / "configs/knowledge_graph/edges.csv")
    calls = [_call(0, [0.05, 0.9, 0.03, 0.02], (("a", "myeloblast", 0.95),) * 5)]
    case = build_case_analysis(calls, rng.normal(size=(1, 16)), np.linspace(0.8, 1, 50), (nodes, edges))
    assert set(case) == {"findings", "diversity", "rare_cell", "rare_cell_summary", "biology_context"}
    assert case["findings"]["flag"] == "insufficient_cells"
    import json
    json.dumps(case)


def test_single_cell_text_and_no_negative_zero():
    calls = [_call(0, [0.9, 0.05, 0.03, 0.02])]
    assert "Only 1 cell analysed;" in abnormal_findings(calls)["statement"]
    assert str(diversity(calls)["shannon_entropy"]) == "0.0"


def test_contract_wording_and_rare_cell_threshold():
    from mem.app.case_analysis import build_case_analysis
    calls = [_call(0, [0.05, 0.9, 0.03, 0.02], (("a", "myeloblast", 0.80),) * 5),
             _call(1, [0.9, 0.05, 0.03, 0.02], (("a", "lymphocyte", 0.99),) * 5)]
    case = build_case_analysis(calls, np.random.default_rng(0).normal(size=(2, 8)), np.linspace(0.85, 1.0, 1001), None)
    s = case["findings"]["statement"].lower()
    for banned in ("leukaemia-suspicious", "leukemia-suspicious", "mrd-positive", "mrd-negative", "confirmed"):
        assert banned not in s
    r = case["rare_cell_summary"]
    assert r["n_flagged"] == 1 and r["ranked_most_unusual"][0] == 0
    assert "quantile of validation kNN-5" in r["threshold_provenance"] and "not MRD" in r["wording"]
    assert "MTDI" in case["diversity"]["measure_name"] and "embedding_dispersion" in case["diversity"]
