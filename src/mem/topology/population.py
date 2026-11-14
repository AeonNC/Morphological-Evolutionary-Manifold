"""Population-level grouping of per-cell embeddings.

Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting.

Contract requirement this module exists to satisfy: "A patient/sample is a
SET of vectors (e1...eN). Do not immediately average the set and discard
heterogeneity." ``PopulationSample.embeddings`` is always the full stacked
array of per-cell vectors for the group; nothing here ever collapses it to
a mean before the caller explicitly asks for a derived statistic.

Accepts either ``EmbeddingRecord`` instances (``mem.embeddings.schema``) or
plain dicts with the same field names, so it does not force a specific
loading path on the caller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

REDUCED_ASSURANCE = "REDUCED_ASSURANCE_NO_GROUP_METADATA"

# Precedence order for which identifier field defines a "population sample",
# matching the protected-hierarchy ordering used by the dataset-layer split
# construction in mem.governance.split_lock -- the most specific biological
# unit (slide) is preferred over broader ones when multiple are present on
# the same record, but any available level is usable.
_GROUP_ID_FIELDS = ("slide_id", "specimen_id", "subject_id", "patient_id")


def _get(record: Any, key: str) -> Optional[Any]:
    if isinstance(record, dict):
        return record.get(key)
    return getattr(record, key, None)


@dataclass
class PopulationSample:
    """A patient/slide/sample population as a SET of per-cell embeddings.

    ``is_synthetic`` must be set True whenever the underlying records are
    known synthetic fixtures (e.g. test data) rather than real patient
    material -- callers must never label a synthetic bag as a real patient.
    """

    sample_id: str
    group_field: str
    record_ids: List[str] = field(default_factory=list)
    embeddings: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    cell_type_composition: Dict[str, int] = field(default_factory=dict)
    sources: Dict[str, int] = field(default_factory=dict)
    splits: Dict[str, int] = field(default_factory=dict)
    quality_flags: Dict[str, int] = field(default_factory=dict)
    sampling_method: str = "all_available"
    is_synthetic: bool = False
    assurance: str = "FULL"

    @property
    def cell_count(self) -> int:
        return len(self.record_ids)


def build_population_samples(
    records: Sequence[Any],
    *,
    is_synthetic: bool,
    group_id_fields: Iterable[str] = _GROUP_ID_FIELDS,
) -> List[PopulationSample]:
    """Group per-cell embedding records into population samples.

    Each record is assigned to a group using the first available (non-null)
    identifier field in ``group_id_fields`` precedence order. A record with
    none of those fields set is still included, but as its own
    singleton group flagged ``REDUCED_ASSURANCE`` -- it is never silently
    dropped, and never silently merged with an unrelated record just to
    avoid the flag.

    ``is_synthetic`` must be supplied explicitly by the caller (there is no
    way to infer it reliably from the records alone); it is stamped onto
    every resulting ``PopulationSample``.
    """
    groups: Dict[str, Dict[str, Any]] = {}
    group_id_fields = list(group_id_fields)

    for idx, record in enumerate(records):
        group_field = None
        group_value = None
        for field_name in group_id_fields:
            value = _get(record, field_name)
            if value:
                group_field = field_name
                group_value = value
                break

        if group_value is None:
            # No group metadata at all: singleton, reduced-assurance group.
            record_id = _get(record, "record_id") or f"record_{idx}"
            group_key = f"__reduced_assurance__{record_id}"
            group_field = "none"
            group_value = group_key
        else:
            group_key = f"{group_field}:{group_value}"

        bucket = groups.setdefault(
            group_key,
            {
                "sample_id": str(group_value),
                "group_field": group_field,
                "record_ids": [],
                "vectors": [],
                "cell_type_composition": {},
                "sources": {},
                "splits": {},
                "quality_flags": {},
            },
        )

        record_id = _get(record, "record_id") or f"record_{idx}"
        bucket["record_ids"].append(record_id)

        vector = _get(record, "embedding_vector")
        bucket["vectors"].append(np.asarray(vector, dtype=np.float64) if vector is not None else None)

        cell_type = _get(record, "cell_type") or _get(record, "patch_source") or "unknown"
        bucket["cell_type_composition"][cell_type] = bucket["cell_type_composition"].get(cell_type, 0) + 1

        source = _get(record, "dataset_name") or "unknown"
        bucket["sources"][source] = bucket["sources"].get(source, 0) + 1

        split = _get(record, "split") or "unknown"
        bucket["splits"][split] = bucket["splits"].get(split, 0) + 1

        quality = _get(record, "quality_status") or "unknown"
        bucket["quality_flags"][quality] = bucket["quality_flags"].get(quality, 0) + 1

    samples = []
    for group_key, bucket in groups.items():
        vectors = [v for v in bucket["vectors"] if v is not None]
        embeddings = np.stack(vectors) if vectors else np.empty((0, 0))
        assurance = REDUCED_ASSURANCE if bucket["group_field"] == "none" else "FULL"
        samples.append(
            PopulationSample(
                sample_id=bucket["sample_id"],
                group_field=bucket["group_field"],
                record_ids=bucket["record_ids"],
                embeddings=embeddings,
                cell_type_composition=bucket["cell_type_composition"],
                sources=bucket["sources"],
                splits=bucket["splits"],
                quality_flags=bucket["quality_flags"],
                is_synthetic=is_synthetic,
                assurance=assurance,
            )
        )
    return samples
