import numpy as np
import pytest

from mem.app.review_assistant import (
    CellCall,
    ReviewAssistantError,
    ReviewPolicy,
    build_report,
    differential,
    review_reasons,
    softmax_t,
    square_crop_box,
)

NAMES = ["lymphocyte", "monocyte", "myeloblast", "neutrophil_segmented"]


def _implemented() -> bool:
    try:
        review_reasons(np.array([1.0, 0, 0, 0]), NAMES, 1.0, ReviewPolicy())
        return True
    except NotImplementedError:
        return False


needs_rule = pytest.mark.skipif(not _implemented(), reason="review_reasons not implemented yet")


def call(i, label, prob, review=()):
    return CellCall(i, (0, 0, 10, 10), 0.9, label, prob, ((label, prob),), tuple(review))


def test_square_crop_box_is_square_and_clipped():
    l, t, r, b = square_crop_box([10, 20, 30, 60], 200, 200, margin=0.0)
    assert (r - l, b - t) == (40, 40)
    l, t, r, b = square_crop_box([0, 0, 20, 20], 100, 100, margin=0.5)
    assert l == 0 and t == 0 and r == 25 and b == 25


def test_square_crop_box_rejects_degenerate():
    with pytest.raises(ReviewAssistantError):
        square_crop_box([10, 10, 10, 20], 100, 100)


def test_softmax_t_temperature_flattens():
    p1, p2 = softmax_t(np.array([2.0, 0.0]), 1.0), softmax_t(np.array([2.0, 0.0]), 2.0)
    assert np.isclose(p1.sum(), 1) and p2[0] < p1[0]
    with pytest.raises(ReviewAssistantError):
        softmax_t(np.array([1.0]), 0.0)


def test_policy_validates_ranges():
    with pytest.raises(ValueError):
        ReviewPolicy(min_top1_prob=1.5)


def test_differential_separates_confident_and_review():
    d = differential([call(0, "lymphocyte", 0.99), call(1, "lymphocyte", 0.6, ["low_confidence"]),
                      call(2, "monocyte", 0.95)])
    assert d["n_cells"] == 3 and d["n_needs_review"] == 1
    lym = d["by_label"][0]
    assert lym["label"] == "lymphocyte" and lym["confident"] == 1 and lym["needs_review"] == 1


def test_report_carries_disclaimer_and_queue_order():
    calls = [call(0, "monocyte", 0.7, ["x"]), call(1, "lymphocyte", 0.5, ["x"]), call(2, "lymphocyte", 0.99)]
    r = build_report(calls, image_sha256="abc", provenance={}, policy=ReviewPolicy())
    assert "Research Use Only" in r["disclaimer"]
    assert r["review_queue_order"] == [1, 0]


def test_empty_image_gives_empty_differential():
    assert differential([])["n_cells"] == 0


@needs_rule
def test_confident_cell_is_not_flagged():
    assert review_reasons(np.array([0.97, 0.01, 0.01, 0.01]), NAMES, 0.9, ReviewPolicy()) == ()


@needs_rule
def test_low_probability_is_flagged():
    assert review_reasons(np.array([0.5, 0.2, 0.2, 0.1]), NAMES, 0.9, ReviewPolicy())


@needs_rule
def test_close_runner_up_is_flagged():
    pol = ReviewPolicy(min_top1_prob=0.5, min_margin=0.2)
    assert review_reasons(np.array([0.55, 0.45, 0.0, 0.0]), NAMES, 0.9, pol)


@needs_rule
def test_weak_detection_is_flagged():
    assert review_reasons(np.array([0.97, 0.01, 0.01, 0.01]), NAMES, 0.3, ReviewPolicy())


@needs_rule
def test_always_review_label_is_flagged_even_when_confident():
    pol = ReviewPolicy(always_review_labels=frozenset({"myeloblast"}))
    assert review_reasons(np.array([0.01, 0.01, 0.97, 0.01]), NAMES, 0.9, pol)


def test_reference_index_returns_most_similar_first():
    from mem.app.review_assistant import ReferenceIndex
    e = np.array([[1, 0], [0, 1], [0.9, 0.1]], dtype=float)
    idx = ReferenceIndex(e, [0, 1, 0], ["a", "b", "c"], NAMES)
    nn = idx.query(np.array([1.0, 0.0]), k=2)
    assert [n[0] for n in nn] == ["a", "c"] and nn[0][1] == "lymphocyte"


def test_reference_index_rejects_misaligned():
    from mem.app.review_assistant import ReferenceIndex
    with pytest.raises(ReviewAssistantError):
        ReferenceIndex(np.zeros((3, 2)), [0, 1], ["a", "b", "c"], NAMES)


@needs_rule
def test_neighbour_disagreement_sends_confident_cell_to_review():
    from mem.app.review_assistant import make_call
    pol = ReviewPolicy(min_neighbour_agreement=0.6)
    nb = [("r1", "monocyte", 0.9), ("r2", "monocyte", 0.9), ("r3", "lymphocyte", 0.8)]
    c = make_call(0, (0, 0, 5, 5), 0.9, np.array([0.97, 0.01, 0.01, 0.01]), NAMES, pol, nb)
    assert c.needs_review and "neighbours_disagree" in c.review[-1]
    c2 = make_call(0, (0, 0, 5, 5), 0.9, np.array([0.97, 0.01, 0.01, 0.01]), NAMES, ReviewPolicy(), nb)
    assert not c2.needs_review


@needs_rule
def test_unfamiliar_cell_is_flagged():
    from mem.app.review_assistant import make_call
    pol = ReviewPolicy(min_reference_similarity=0.8)
    nb = [("r1", "lymphocyte", 0.55), ("r2", "lymphocyte", 0.50)]
    c = make_call(0, (0, 0, 5, 5), 0.9, np.array([0.97, 0.01, 0.01, 0.01]), NAMES, pol, nb)
    assert c.needs_review and c.review[-1].startswith("unfamiliar_appearance")
