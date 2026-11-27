"""Layer 14 leakage-study locks (scripts/build_cnmc_cv_locks.py)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "build_cnmc_cv_locks", Path(__file__).resolve().parents[1] / "scripts" / "build_cnmc_cv_locks.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _base():
    members = {}
    for p in range(20):
        lab = "all" if p < 12 else "hem"
        split = "test" if p >= 17 else ("val" if p % 5 == 0 else "train")
        for c in range(10):
            members[f"cnmc:{lab}/P{p}_c{c}"] = {"split": split, "label": lab, "patient_id": f"P{p}",
                                                "member": f"x/P{p}_{c}.bmp", "file_sha256": "0" * 64}
    dups = [["cnmc:all/P1_c0", "cnmc:all/P1_c1"]]
    return {"members": members, "excluded": {}, "duplicate_groups": dups, "membership_hash": "h",
            "archive_sha256": "a"}


def test_grouped_folds_are_patient_disjoint_and_leaky_folds_overlap():
    locks, summ = mod.build(_base())
    assert len(locks) == 10
    for k in range(5):
        assert summ[f"cnmc_grouped_f{k}"]["val_patients_also_in_train"] == 0
    assert sum(summ[f"cnmc_leaky_f{k}"]["val_patients_also_in_train"] for k in range(5)) > 0


def test_every_dev_cell_is_val_exactly_once_and_test_never_used():
    base = _base()
    locks, _ = mod.build(base)
    for arm in ("grouped", "leaky"):
        seen = {}
        for k in range(5):
            mem, exc, dups, _ = locks[f"cnmc_{arm}_f{k}"]
            assert not any(m["split"] == "test" for m in mem.values())
            assert all(base["members"][r]["split"] == "test" for r in exc)
            for r, m in mem.items():
                if m["split"] == "val":
                    seen[r] = seen.get(r, 0) + 1
        dev = [r for r, m in base["members"].items() if m["split"] != "test"]
        assert sorted(seen) == sorted(dev) and set(seen.values()) == {1}


def test_duplicate_groups_stay_together_in_leaky_arm():
    locks, _ = mod.build(_base())
    for k in range(5):
        mem = locks[f"cnmc_leaky_f{k}"][0]
        assert mem["cnmc:all/P1_c0"]["split"] == mem["cnmc:all/P1_c1"]["split"]
