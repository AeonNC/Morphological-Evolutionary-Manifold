"""Gate, lock and bookkeeping tests for detector training (no Ultralytics, no GPU).

A fake YOLO object stands in for Ultralytics so that what is tested is MEM's
own logic: lock verification, approval, membership-only materialisation,
test-access protection, resume checks and manifest contents.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mem.detection.membership_lock import MembershipLock, MembershipLockError
from mem.detection.train_run import DetectorRunConfig, evaluate_test_once, resume_training, run_training
from mem.detection.training_gate import TrainingGateError
from mem.detection.yolo_dataset import materialise_yolo_dataset

ROOT = "TXL-PBC_Dataset/TXL-PBC"


def _png(v):
    b = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), v, np.uint8)).save(b, format="PNG")
    return b.getvalue()


@pytest.fixture
def archive(tmp_path):
    p = tmp_path / "txl.zip"
    layout = {"train": ["a", "b", "c"], "val": ["d", "e"], "test": ["f", "g"]}
    with zipfile.ZipFile(p, "w") as z:
        for i, (split, stems) in enumerate(layout.items()):
            for j, s in enumerate(stems):
                z.writestr(f"{ROOT}/images/{split}/{s}.png", _png(10 * i + j))
                z.writestr(f"{ROOT}/labels/{split}/{s}.txt", "0 0.5 0.5 0.1 0.1\n")
    return p


def _lock(archive, excluded=("e",)):
    members, exc = {}, {}
    with zipfile.ZipFile(archive) as z:
        for m in z.namelist():
            if "/images/" in m:
                split, name = m.split("/")[-2:]
                stem = name[:-4]
                rec = {"split": split, "file_sha256": hashlib.sha256(z.read(m)).hexdigest(), "member": m}
                if stem in excluded:
                    exc[f"txl_pbc:{stem}"] = {"reason": "near-duplicate of a train record", **rec}
                else:
                    members[f"txl_pbc:{stem}"] = rec
    return MembershipLock("txl_pbc", "archsha", members, exc, [["txl_pbc:a", "txl_pbc:e"]],
                          {"adjudication": "test.json", "independence_level": "image"}).seal()


def _approved(lock):
    lock.record_approval(approved_by="Test Reviewer", approved_membership_hash=lock.membership_hash,
                         evidence="unit test")
    return lock


# ─── lock ────────────────────────────────────────────────────────────────────

def test_seal_and_tamper_detected(archive):
    lock = _approved(_lock(archive))
    lock.verify()
    lock.members["txl_pbc:a"]["split"] = "test"  # move a record after approval
    with pytest.raises(MembershipLockError):
        lock.verify()


def test_unapproved_lock_rejected(archive):
    with pytest.raises(MembershipLockError, match="approval"):
        _lock(archive).verify()


def test_approval_json_field_alone_is_not_enough(archive, tmp_path):
    lock = _lock(archive)
    lock.approval = {"status": "APPROVED"}  # hand-edited approval: no approver, wrong/no hash
    with pytest.raises(MembershipLockError):
        lock.verify()


def test_approval_for_other_hash_refused(archive):
    lock = _lock(archive)
    with pytest.raises(MembershipLockError):
        lock.record_approval(approved_by="X", approved_membership_hash="0" * 64, evidence="e")


def test_duplicate_group_across_partitions_rejected(archive):
    # 'e' (val) stays a member while grouped with 'a' (train): sealing must refuse
    with pytest.raises(MembershipLockError, match="spans partitions"):
        _lock(archive, excluded=())


def test_save_refuses_overwrite_and_roundtrips(archive, tmp_path):
    lock = _approved(_lock(archive))
    p = tmp_path / "lock.json"
    lock.save(p)
    with pytest.raises(FileExistsError):
        lock.save(p)
    MembershipLock.load(p).verify()


# ─── materialisation ─────────────────────────────────────────────────────────

def test_materialise_only_locked_members_and_no_test(archive, tmp_path):
    lock = _approved(_lock(archive))
    out = tmp_path / "data"
    rec = materialise_yolo_dataset(lock, archive, out)
    assert rec["written"] == {"train": 3, "val": 1}
    assert not (out / "images" / "test").exists()
    assert not (out / "images" / "val" / "e.png").exists()  # excluded duplicate never written
    assert "test:" not in (out / "data.yaml").read_text()


def test_materialise_hash_mismatch(archive, tmp_path):
    lock = _lock(archive)
    lock.members["txl_pbc:a"]["file_sha256"] = "0" * 64
    lock.seal()
    _approved(lock)
    with pytest.raises(MembershipLockError, match="Hash mismatch"):
        materialise_yolo_dataset(lock, archive, tmp_path / "d")


def test_materialise_refuses_nonempty_dir(archive, tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x").write_text("x")
    with pytest.raises(FileExistsError):
        materialise_yolo_dataset(_approved(_lock(archive)), archive, tmp_path / "d")


# ─── training run with a fake YOLO ───────────────────────────────────────────

class _Box:
    map, map50, map75, mp, mr = 0.5, 0.8, 0.55, 0.7, 0.75
    maps = [0.6, 0.5, 0.4]


class _Res:
    box = _Box()
    names = {0: "WBC", 1: "RBC", 2: "Platelet"}


class FakeYOLO:
    calls = []

    def __init__(self, weights):
        self.weights = weights

    def train(self, **kw):
        FakeYOLO.calls.append(("train", kw))
        if kw.get("resume"):
            run = Path(self.weights).parents[2]
        else:
            assert "\ntest:" not in Path(kw["data"]).read_text()
            run = Path(kw["project"])
        w = run / "train" / "weights"
        w.mkdir(parents=True, exist_ok=True)
        (w / "best.pt").write_bytes(b"best")
        (w / "last.pt").write_bytes(b"last")

    def val(self, **kw):
        FakeYOLO.calls.append(("val", kw))
        return _Res()


@pytest.fixture
def cfg(archive, tmp_path):
    lock = _approved(_lock(archive))
    lp = tmp_path / "lock.json"
    lock.save(lp)
    src = tmp_path / "src.json"
    src.write_text(json.dumps({"dataset_name": "txl_pbc", "approval_status": "APPROVED",
                               "approved_by": "Test Reviewer", "license_evidence": "MIT file"}))
    w = tmp_path / "yolo11s.pt"
    w.write_bytes(b"weights")
    return DetectorRunConfig(run_id="r1", lock_path=str(lp), archive_path=str(archive),
                             source_registry_path=str(src), weights_path=str(w),
                             weights_declared_source="test", work_dir=str(tmp_path / "work"),
                             runs_root=str(tmp_path / "runs"), epochs=1)


def test_run_completes_and_records_manifest(cfg, tmp_path):
    run = run_training(cfg, repo_root=tmp_path, yolo_factory=FakeYOLO)
    m = json.loads((run / "run_manifest.json").read_text())
    assert m["status"] == "COMPLETED_VAL"
    assert m["data"]["counts"] == {"train": 3, "val": 1, "test": 2, "excluded": 1}
    assert m["weights"]["sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert m["val_metrics"]["split"] == "val" and m["val_metrics"]["map50_95"] == 0.5
    assert "train/weights/best.pt" in m["output_hashes"]
    assert m["test_evaluated"] is False and not (run / "test_metrics.json").exists()


def test_unapproved_source_blocks_training(cfg, tmp_path):
    Path(cfg.source_registry_path).write_text(json.dumps({"approval_status": "PENDING"}))
    with pytest.raises(TrainingGateError, match="Source registry"):
        run_training(cfg, repo_root=tmp_path, yolo_factory=FakeYOLO)


def test_existing_run_dir_not_overwritten(cfg, tmp_path):
    run_training(cfg, repo_root=tmp_path, yolo_factory=FakeYOLO)
    with pytest.raises(FileExistsError):
        run_training(cfg, repo_root=tmp_path, yolo_factory=FakeYOLO)


def test_test_evaluation_once_and_logged(cfg, tmp_path):
    run = run_training(cfg, repo_root=tmp_path, yolo_factory=FakeYOLO)
    with pytest.raises(ValueError):
        evaluate_test_once(run, reason="", requested_by="", yolo_factory=FakeYOLO)
    m = evaluate_test_once(run, reason="final baseline report", requested_by="Reviewer", yolo_factory=FakeYOLO)
    assert m["split"] == "test"
    assert len((run / "test_access_log.jsonl").read_text().splitlines()) == 1
    with pytest.raises(RuntimeError, match="already evaluated"):
        evaluate_test_once(run, reason="again", requested_by="Reviewer", yolo_factory=FakeYOLO)


def test_test_eval_refused_if_checkpoint_changed(cfg, tmp_path):
    run = run_training(cfg, repo_root=tmp_path, yolo_factory=FakeYOLO)
    (run / "train" / "weights" / "best.pt").write_bytes(b"swapped")
    with pytest.raises(RuntimeError, match="changed"):
        evaluate_test_once(run, reason="r", requested_by="Reviewer", yolo_factory=FakeYOLO)


def test_resume_rebuilds_data_and_refuses_changed_lock(cfg, tmp_path):
    run = run_training(cfg, repo_root=tmp_path, yolo_factory=FakeYOLO)
    import shutil
    shutil.rmtree(Path(cfg.work_dir))  # simulate a Colab runtime reset
    resume_training(run, repo_root=tmp_path, yolo_factory=FakeYOLO)
    assert (Path(cfg.work_dir) / "r1_data" / "data.yaml").exists()
    m = json.loads((run / "run_manifest.json").read_text())
    assert m["status"] == "COMPLETED_VAL" and len(m["resumes"]) == 1
    # now change the lock: resume must refuse
    lock = MembershipLock.load(Path(cfg.lock_path))
    lock.excluded.clear()
    lock.duplicate_groups.clear()
    lock.seal()
    _approved(lock)
    lock.save(Path(cfg.lock_path), overwrite=True)
    with pytest.raises(MembershipLockError, match="changed"):
        resume_training(run, repo_root=tmp_path, yolo_factory=FakeYOLO)


# ─── recall analysis with a fake predictor ───────────────────────────────────

class _T:
    def __init__(self, v):
        self.v = v

    def tolist(self):
        return self.v


class _Boxes:
    def __init__(self, xyxy, cls, conf):
        self.xyxy, self.cls, self.conf = _T(xyxy), _T(cls), _T(conf)


class FakePredictor:
    """Finds the WBC in image 'd' only (8x8 image, label box 0.5 0.5 0.1 0.1 -> [3.6,3.6,4.4,4.4])."""

    def __init__(self, w):
        pass

    def predict(self, im, **kw):
        class R:
            boxes = _Boxes([[3.6, 3.6, 4.4, 4.4]], [0], [0.9])
        return [R()]


def test_recall_analysis_val_only(archive, tmp_path):
    from mem.detection.recall_analysis import analyse_val_recall
    lock = _approved(_lock(archive))
    rep = analyse_val_recall(lock, archive, tmp_path / "best.pt", tmp_path / "out", yolo_factory=FakePredictor)
    assert rep["split"] == "val" and rep["n_images"] == 1  # 'e' excluded, test untouched
    assert rep["recall"] == 1.0 and rep["per_class"]["WBC"]["ground_truths"] == 1
    assert (tmp_path / "out" / "val_recall_report.json").exists()


# ─── Layer 04 patch pipeline ─────────────────────────────────────────────────

def _big_archive(tmp_path):
    """64x64 images with one WBC box each so crops are non-trivial."""
    p = tmp_path / "big.zip"
    with zipfile.ZipFile(p, "w") as z:
        for split, stems in {"train": ["a", "b"], "val": ["d"], "test": ["f"]}.items():
            for s in stems:
                b = io.BytesIO()
                Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(b, format="PNG")
                z.writestr(f"{ROOT}/images/{split}/{s}.png", b.getvalue())
                z.writestr(f"{ROOT}/labels/{split}/{s}.txt", "0 0.5 0.5 0.25 0.25\n0 0.5 0.5 0.25 0.25\n1 0.2 0.2 0.1 0.1\n")
    return p


class FakeWBCDetector:
    def __init__(self, w):
        pass

    def predict(self, im, **kw):
        class R:  # one WBC overlapping the GT box, one spurious WBC far away, one RBC
            boxes = _Boxes([[24, 24, 40, 40], [0, 50, 10, 60], [10, 10, 16, 16]], [0, 0, 1], [0.9, 0.4, 0.8])
        return [R()]


def _big_lock(p):
    members = {}
    with zipfile.ZipFile(p) as z:
        for m in z.namelist():
            if "/images/" in m:
                split, name = m.split("/")[-2:]
                members[f"txl_pbc:{name[:-4]}"] = {"split": split, "file_sha256": hashlib.sha256(z.read(m)).hexdigest(), "member": m}
    return _approved(MembershipLock("txl_pbc", "x", members, {}, [], {"adjudication": "t"}).seal())


def test_gt_patches_inherit_lock_split_and_dedupe_labels(tmp_path):
    from mem.detection.patch_pipeline import extract_wbc_patches
    p = _big_archive(tmp_path)
    s = extract_wbc_patches(_big_lock(p), p, tmp_path / "gt", mode="ground_truth")
    assert s["counts"]["train"]["patches"] == 2 and s["counts"]["val"]["patches"] == 1  # duplicate label row counted once
    assert "test" not in s["counts"]
    rows = [json.loads(l) for l in (tmp_path / "gt" / "patches.jsonl").read_text().splitlines()]
    assert {r["split"] for r in rows} == {"train", "val"}
    assert all(r["split_lock_id"] == s["membership_hash"] and r["patch_source"] == "ground_truth" for r in rows)
    assert all((tmp_path / "gt" / r["patch_path"]).exists() for r in rows)


def test_detector_patches_linked_to_gt_or_marked_unmatched(tmp_path):
    from mem.detection.patch_pipeline import extract_wbc_patches
    p = _big_archive(tmp_path)
    ck = tmp_path / "best.pt"
    ck.write_bytes(b"w")
    s = extract_wbc_patches(_big_lock(p), p, tmp_path / "det", mode="detector_prediction", checkpoint=ck,
                            detector_run_id="r1", yolo_factory=FakeWBCDetector)
    c = s["counts"]["train"]
    assert c["patches"] == 4 and c["matched_gt"] == 2 and c["unmatched"] == 2  # RBC detections ignored
    rows = [json.loads(l) for l in (tmp_path / "det" / "patches.jsonl").read_text().splitlines()]
    assert all(r["detector_checkpoint_hash"] == hashlib.sha256(b"w").hexdigest() for r in rows)


def test_patch_test_access_requires_flag_and_reason(tmp_path):
    from mem.detection.patch_pipeline import extract_wbc_patches
    p = _big_archive(tmp_path)
    lock = _big_lock(p)
    with pytest.raises(MembershipLockError):
        extract_wbc_patches(lock, p, tmp_path / "x", mode="ground_truth", splits=("test",))
    with pytest.raises(ValueError):
        extract_wbc_patches(lock, p, tmp_path / "y", mode="ground_truth", include_test=True)
    s = extract_wbc_patches(lock, p, tmp_path / "z", mode="ground_truth", include_test=True,
                            test_reason="downstream eval", requested_by="tester")
    assert s["counts"]["test"]["patches"] == 1
    assert (tmp_path / "z" / "test_access_log.jsonl").exists()
