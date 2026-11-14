"""Layer 07 calibration protocol (validation-only, out-of-sample assessment).

Differences from ``TemperatureScaler`` (kept for compatibility):

* Membership, not a split string: every record id must belong to the locked
  **val** partition, checked against the lock.
* Out-of-sample assessment: val is split deterministically and
  class-stratified into ``calib_fit`` and ``calib_eval`` halves. The
  temperature is fitted on ``calib_fit`` and judged on ``calib_eval``.
  Metrics on the fitting half are reported separately and labelled
  ``in_sample``.
* Positive temperature by construction (optimise log T).
* Metrics under ``no_grad``: NLL, Brier, top-label ECE (15 equal-width bins),
  plus the confidence/accuracy reliability table.

Note: the same val partition was used for checkpoint selection, so even the
``calib_eval`` half is not fully independent of model development. This is
stated in every report produced here.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from mem.detection.membership_lock import MembershipLock, MembershipLockError


def split_for_calibration(record_ids: Sequence[str], labels: Sequence[int], *, salt: str = "calib-v1"
                          ) -> Tuple[List[int], List[int]]:
    """Deterministic, class-stratified 50/50 split of row indices into (fit, eval).

    Within each class, rows are ordered by sha256(salt + record_id) and
    alternated, so the split depends only on ids, not on row order or RNG state.
    """
    by_class: Dict[int, List[Tuple[str, int]]] = {}
    for i, (rid, y) in enumerate(zip(record_ids, labels)):
        by_class.setdefault(int(y), []).append((hashlib.sha256((salt + rid).encode()).hexdigest(), i))
    fit, ev = [], []
    for y in sorted(by_class):
        for k, (_, i) in enumerate(sorted(by_class[y])):
            (fit if k % 2 == 0 else ev).append(i)
    return sorted(fit), sorted(ev)


def fit_temperature(logits: np.ndarray, labels: np.ndarray, *, max_iter: int = 200) -> float:
    import torch
    import torch.nn.functional as F
    z = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def calibration_metrics(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0, n_bins: int = 15
                        ) -> Dict[str, object]:
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        z = torch.as_tensor(logits, dtype=torch.float64) / temperature
        y = torch.as_tensor(labels, dtype=torch.long)
        p = F.softmax(z, dim=1)
        conf, pred = p.max(1)
        correct = pred.eq(y).double()
        edges = torch.linspace(0, 1, n_bins + 1, dtype=torch.float64)
        ece, table = 0.0, []
        for i in range(n_bins):
            m = (conf > edges[i]) & (conf <= edges[i + 1])
            if m.any():
                gap = (conf[m].mean() - correct[m].mean()).abs().item()
                w = m.double().mean().item()
                ece += gap * w
                table.append({"bin": [round(edges[i].item(), 4), round(edges[i + 1].item(), 4)], "n": int(m.sum()),
                              "confidence": conf[m].mean().item(), "accuracy": correct[m].mean().item()})
        nll = F.cross_entropy(z, y).item()
        brier = ((p - F.one_hot(y, p.shape[1]).double()) ** 2).sum(1).mean().item()
    return {"n": int(len(y)), "temperature": temperature, "accuracy": correct.mean().item(), "nll": nll,
            "brier": brier, "ece_top_label_15bin": ece, "reliability": table}


def run_calibration(record_ids: Sequence[str], logits: np.ndarray, labels: np.ndarray, lock: MembershipLock
                    ) -> Dict[str, object]:
    lock.verify(require_approval=True)
    val = set(lock.ids("val"))
    outside = [r for r in record_ids if r not in val]
    if outside:
        raise MembershipLockError(f"{len(outside)} records are not locked val members (e.g. {outside[0]})")
    fit_i, ev_i = split_for_calibration(record_ids, labels)
    t = fit_temperature(logits[fit_i], labels[fit_i])
    return {
        "protocol": "temperature scaling; fit on calib_fit half of val; assess on calib_eval half",
        "caveat": "val was also used for checkpoint selection; calib_eval is held out from the temperature fit only",
        "n_fit": len(fit_i), "n_eval": len(ev_i), "temperature": t,
        "calib_eval_before": calibration_metrics(logits[ev_i], labels[ev_i], 1.0),
        "calib_eval_after": calibration_metrics(logits[ev_i], labels[ev_i], t),
        "in_sample_calib_fit_after": calibration_metrics(logits[fit_i], labels[fit_i], t),
    }
