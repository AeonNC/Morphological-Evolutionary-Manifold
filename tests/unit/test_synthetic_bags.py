import numpy as np
import pytest

from mem.topology.synthetic_bags import make_bags, shannon_entropy


def _pool():
    # 4 classes x 200 cells, plus one rare class of 10 cells
    labels = np.concatenate([np.full(200, c) for c in range(4)] + [np.full(10, 4)])
    return labels, ["a", "b", "c", "d", "rare"]


def test_factorial_size_and_flags():
    y, names = _pool()
    bags = make_bags(y, names, ks=[1, 2, 4], alphas=[0.5, 5.0], sizes=[50, 100], replicates=3, seed=0, min_pool=100)
    assert len(bags) == 3 * 2 * 2 * 3
    assert all(b.is_synthetic and b.assurance == "SYNTHETIC_BAG" for b in bags)


def test_bag_contents_match_realized_counts_and_no_within_bag_reuse():
    y, names = _pool()
    for b in make_bags(y, names, ks=[2, 4], alphas=[1.0], sizes=[120], replicates=5, seed=1, min_pool=120):
        assert len(b.indices) == b.design["n"] == sum(b.realized_counts.values())
        assert len(set(b.indices.tolist())) == len(b.indices)
        got = {names[c]: int((y[b.indices] == c).sum()) for c in set(y[b.indices].tolist())}
        assert got == b.realized_counts


def test_rare_class_never_used_and_k_too_large_refused():
    y, names = _pool()
    bags = make_bags(y, names, ks=[4], alphas=[1.0], sizes=[40], replicates=10, seed=2)
    assert all("rare" not in b.realized_counts for b in bags)
    with pytest.raises(ValueError, match="eligible"):
        make_bags(y, names, ks=[5], alphas=[1.0], sizes=[40], replicates=1, seed=0)


def test_deterministic_given_seed():
    y, names = _pool()
    a = make_bags(y, names, ks=[2], alphas=[1.0], sizes=[30], replicates=2, seed=7)
    b = make_bags(y, names, ks=[2], alphas=[1.0], sizes=[30], replicates=2, seed=7)
    assert all(np.array_equal(x.indices, z.indices) for x, z in zip(a, b))


def test_shannon_entropy():
    assert shannon_entropy([10]) == 0.0
    assert shannon_entropy([5, 5]) == pytest.approx(np.log(2))
    assert shannon_entropy([0, 3, 0]) == 0.0


def test_min_pool_below_bag_size_refused():
    y, names = _pool()
    with pytest.raises(ValueError, match="largest bag size"):
        make_bags(y, names, ks=[1], alphas=[1.0], sizes=[150], replicates=1, seed=0, min_pool=100)
