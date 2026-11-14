"""Simulated MRD-style rare-cell mixture bags for anomaly-detection evaluation.

Previously, ``MixtureBuilder`` sampled directly from a raw manifest by
``disease_label == 'normal'`` / ``!= 'normal'`` with no connection whatsoever
to a locked split, no distinction between a patient's diagnosis and a cell's
own annotated label (the exact "a cell from a leukemia patient is not
automatically a malignant cell" risk the contract names), no recorded
provenance beyond the raw record dicts, no source-confounding awareness, and
module-level ``random`` (unseeded, irreproducible). This rewrite is a real
mixture-design tool integrated with the rest of the dataset layer.

Scope reminder: a mixture bag and its "prevalence" are an artificial
construction for evaluating detection methods. Nothing here claims a
clinical detection limit, and reusing held-out cells across bags (see
``allow_cell_reuse``) does not create additional independent patients.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from mem.data.validator import MembershipError, check_label_promotion_risk, validate_membership


class MixtureLabelRiskError(ValueError):
    """Raised when mixture construction would rely on patient-promoted cell labels."""


@dataclass
class BagProvenance:
    """Full provenance for one simulated mixture bag -- not just the cell dicts."""
    bag_id: str
    prevalence_target: float
    prevalence_actual: float
    bag_size: int
    n_abnormal: int
    n_normal: int
    record_ids: List[str] = field(default_factory=list)
    source_counts: Dict[str, int] = field(default_factory=dict)
    confounding: str = "within_source"  # "within_source" (primary) or "cross_source" (stress test)
    kind: str = "mixed"  # "mixed" or "all_normal"


@dataclass
class MixtureBag:
    cells: List[Dict[str, Any]]
    provenance: BagProvenance


class MixtureBuilder:
    """Builds simulated rare-cell mixture bags from a locked dataset split.

    Args:
        records: Cell-level records (e.g. from a loaded manifest), each a
            mapping with at least a record-id field, a cell-level label
            field, and (ideally) a ``source`` field for confounding control.
        cell_label_col: Column holding the cell's own annotated label.
            Deliberately distinct from any patient-level diagnosis column --
            passing the same column name for both is rejected.
        record_id_col: Column holding each record's unique ID.
        source_col: Optional column used for source-confounding bookkeeping.
        locked_member_ids: Record IDs that are genuine, locked members of
            ``claimed_split`` (e.g. ``SplitLock.group_identifiers["test"]``).
            When given, every record used to build a bag is validated
            against it via ``mem.data.validator.validate_membership`` --
            mixtures cannot silently be built from leaked/unlocked records.
        seed: Seed for this builder's own local RNG (reproducible, never the
            global ``random`` module).
    """

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        cell_label_col: str = "disease_label",
        patient_diagnosis_col: Optional[str] = None,
        record_id_col: str = "record_id",
        source_col: str = "source",
        locked_member_ids: Optional[Sequence[str]] = None,
        claimed_split: str = "test",
        seed: int = 42,
    ) -> None:
        if patient_diagnosis_col is not None and patient_diagnosis_col == cell_label_col:
            raise MixtureLabelRiskError(
                "cell_label_col and patient_diagnosis_col must be different columns -- "
                "using the same column for both would mean every cell silently inherits "
                "its patient's diagnosis as its own label."
            )
        self.records = list(records)
        self.cell_label_col = cell_label_col
        self.record_id_col = record_id_col
        self.source_col = source_col
        self.claimed_split = claimed_split
        self._rng = np.random.default_rng(seed)

        if locked_member_ids is not None:
            record_ids = [r.get(record_id_col) for r in self.records]
            validate_membership(record_ids, locked_member_ids=locked_member_ids, claimed_split=claimed_split)

        self.label_promotion_flags = check_label_promotion_risk(self.records)

        self._normal_records = [r for r in self.records if not r.get(cell_label_col) or r.get(cell_label_col) == "normal"]
        self._abnormal_records = [r for r in self.records if r.get(cell_label_col) and r.get(cell_label_col) != "normal"]

    @classmethod
    def from_parquet(cls, manifest_path: Path, **kwargs) -> "MixtureBuilder":
        import pandas as pd
        df = pd.read_parquet(manifest_path)
        return cls(df.to_dict("records"), **kwargs)

    def create_prevalence_suite(
        self,
        prevalences: Sequence[float],
        bag_size: int = 1000,
        n_bags: int = 10,
        allow_cell_reuse: bool = True,
    ) -> Dict[float, List[MixtureBag]]:
        """Build mixtures for multiple prevalence levels.

        Returns a dict of ``prevalence -> [MixtureBag, ...]``, each bag
        carrying full :class:`BagProvenance`. ``allow_cell_reuse=True`` (the
        default, since synthetic/held-out abnormal cells are typically scarce)
        means the same abnormal cell may appear in more than one bag; this is
        disclosed on the builder (``self.allow_cell_reuse``) rather than
        implied, and does not make bags statistically independent of each
        other -- callers computing cross-bag confidence intervals must
        account for this dependency, not treat bags as i.i.d.
        """
        self.allow_cell_reuse = allow_cell_reuse
        suite: Dict[float, List[MixtureBag]] = {}
        for p in prevalences:
            suite[p] = self._generate_mixture(p, bag_size=bag_size, n_bags=n_bags, allow_cell_reuse=allow_cell_reuse)
        return suite

    def all_normal_bags(self, bag_size: int = 1000, n_bags: int = 5, source: Optional[str] = None) -> List[MixtureBag]:
        """Control bags containing zero abnormal cells, optionally restricted to one source.

        Required by the contract's MIXTURE DESIGN section ("include all-normal
        bags from each source") -- these are what ``AnomalyEvaluator``'s
        all-normal false-alert-rate metric is computed against.
        """
        pool = self._normal_records
        if source is not None:
            pool = [r for r in pool if r.get(self.source_col) == source]
        bags: List[MixtureBag] = []
        for i in range(n_bags):
            n = min(bag_size, len(pool))
            idx = self._rng.choice(len(pool), size=n, replace=False) if pool else np.array([], dtype=int)
            cells = [pool[j] for j in idx]
            bags.append(self._build_bag(cells, abnormal_cells=[], prevalence_target=0.0, bag_size=bag_size, bag_id=f"all_normal_{source or 'any'}_{i}", kind="all_normal"))
        return bags

    def _generate_mixture(self, prevalence: float, *, bag_size: int, n_bags: int, allow_cell_reuse: bool) -> List[MixtureBag]:
        if not self._abnormal_records:
            raise ValueError("No abnormal-labeled records available to build mixtures from.")
        bags: List[MixtureBag] = []
        for i in range(n_bags):
            n_abnormal = int(round(bag_size * prevalence))
            n_normal = bag_size - n_abnormal

            n_abnormal_available = len(self._abnormal_records)
            if not allow_cell_reuse and n_abnormal > n_abnormal_available:
                raise ValueError(
                    f"Requested {n_abnormal} abnormal cells per bag but only "
                    f"{n_abnormal_available} are available and allow_cell_reuse=False."
                )
            replace_abnormal = allow_cell_reuse and n_abnormal > n_abnormal_available
            abn_idx = self._rng.choice(n_abnormal_available, size=n_abnormal, replace=replace_abnormal)
            selected_abnormal = [self._abnormal_records[j] for j in abn_idx]

            norm_idx = self._rng.choice(len(self._normal_records), size=min(n_normal, len(self._normal_records)), replace=False)
            selected_normal = [self._normal_records[j] for j in norm_idx]

            bag_cells = selected_abnormal + selected_normal
            order = self._rng.permutation(len(bag_cells))
            bag_cells = [bag_cells[k] for k in order]

            bags.append(
                self._build_bag(
                    bag_cells,
                    abnormal_cells=selected_abnormal,
                    normal_cells=selected_normal,
                    prevalence_target=prevalence,
                    bag_size=bag_size,
                    bag_id=f"mix_p{prevalence}_{i}",
                    kind="mixed",
                )
            )
        return bags

    def _build_bag(
        self,
        cells: List[Dict[str, Any]],
        *,
        abnormal_cells: List[Dict[str, Any]],
        normal_cells: List[Dict[str, Any]] = (),
        prevalence_target: float,
        bag_size: int,
        bag_id: str,
        kind: str,
    ) -> MixtureBag:
        record_ids = [str(c.get(self.record_id_col, "")) for c in cells]
        sources = Counter(str(c.get(self.source_col, "unknown")) for c in cells)
        abnormal_sources = {str(c.get(self.source_col, "unknown")) for c in abnormal_cells}
        normal_sources = {str(c.get(self.source_col, "unknown")) for c in normal_cells} or {
            str(c.get(self.source_col, "unknown")) for c in cells
        }
        confounding = "within_source" if (not abnormal_sources or abnormal_sources <= normal_sources or normal_sources <= abnormal_sources) else "cross_source"

        n_abnormal_actual = len(abnormal_cells)
        provenance = BagProvenance(
            bag_id=bag_id,
            prevalence_target=prevalence_target,
            prevalence_actual=(n_abnormal_actual / len(cells)) if cells else 0.0,
            bag_size=len(cells),
            n_abnormal=n_abnormal_actual,
            n_normal=len(cells) - n_abnormal_actual,
            record_ids=record_ids,
            source_counts=dict(sources),
            confounding=confounding,
            kind=kind,
        )
        return MixtureBag(cells=cells, provenance=provenance)
