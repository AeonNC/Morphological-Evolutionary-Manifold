"""Layer 08: synthetic population bags with known composition.

MLL23 has no patient/specimen/slide ids, so no real population unit exists.
A *synthetic bag* is a set of single-cell records drawn from one permitted
partition to a pre-specified cell-type composition. Because the composition
is known, a descriptor's ability to track diversity can be measured against
ground truth. Bags are NOT patients, specimens or clones; every bag is stamped
``is_synthetic=True`` and ``assurance="SYNTHETIC_BAG"``.

Design (pre-registered, see docs/stages/LAYER_08_PLAN.md):
* factors: number of cell types k, Dirichlet evenness alpha, bag size n;
* types eligible for a bag: classes with >= ``min_pool`` cells in the pool
  (rare classes cannot fill bags without heavy reuse);
* sampling within a bag is without replacement; a cell can appear in several
  bags, so bags are not independent (CIs over bags are optimistic; reported).

Research Use Only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class SyntheticBag:
    bag_id: str
    indices: np.ndarray  # row indices into the pool arrays
    design: Dict[str, float]
    target_composition: Dict[str, float]
    realized_counts: Dict[str, int]
    is_synthetic: bool = True
    assurance: str = "SYNTHETIC_BAG"
    notes: List[str] = field(default_factory=list)


def shannon_entropy(counts: Sequence[float]) -> float:
    c = np.asarray([x for x in counts if x > 0], dtype=float)
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def make_bags(labels: np.ndarray, class_names: Sequence[str], *, ks: Sequence[int], alphas: Sequence[float],
              sizes: Sequence[int], replicates: int, seed: int, min_pool: int = 100) -> List[SyntheticBag]:
    """Generate the full factorial of synthetic bags from one pool of labelled cells."""
    if min_pool < max(sizes):
        raise ValueError(f"min_pool={min_pool} < largest bag size {max(sizes)}: an eligible class could not "
                         "fill a single-type bag without reuse")
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    pools = {c: np.flatnonzero(labels == c) for c in range(len(class_names))}
    eligible = [c for c, idx in pools.items() if idx.size >= min_pool]
    if not eligible:
        raise ValueError(f"no class has >= {min_pool} cells in the pool")
    bags: List[SyntheticBag] = []
    for k in ks:
        if k > len(eligible):
            raise ValueError(f"k={k} exceeds the {len(eligible)} eligible classes")
        for a in alphas:
            for n in sizes:
                for r in range(replicates):
                    types = rng.choice(eligible, size=k, replace=False)
                    w = rng.dirichlet([a] * k) if k > 1 else np.ones(1)
                    counts = rng.multinomial(n, w)
                    notes = []
                    for t, ct in zip(types, counts):
                        if ct > pools[t].size:
                            raise ValueError(f"class {class_names[t]} has {pools[t].size} cells, bag needs {ct}")
                    idx = np.concatenate([rng.choice(pools[t], size=ct, replace=False)
                                          for t, ct in zip(types, counts) if ct > 0])
                    realized = {class_names[t]: int(ct) for t, ct in zip(types, counts) if ct > 0}
                    if len(realized) < k:
                        notes.append(f"{k - len(realized)} chosen type(s) received 0 cells")
                    bags.append(SyntheticBag(
                        bag_id=f"k{k}_a{a}_n{n}_r{r}", indices=idx,
                        design={"k": k, "alpha": a, "n": n, "replicate": r},
                        target_composition={class_names[t]: float(x) for t, x in zip(types, w)},
                        realized_counts=realized, notes=notes))
    return bags
