"""Gates of the one-time classifier test evaluation (checked before any heavy import or test read)."""
import json

import pytest

from mem.evaluation.locked_test_classifier import TestAccessError, evaluate_classifier_test_once


def _run(tmp_path, **man):
    (tmp_path / "run_manifest.json").write_text(json.dumps({"status": "COMPLETED_VAL", "config": {}, **man}))
    return tmp_path


def test_refuses_unfinished_run(tmp_path):
    with pytest.raises(TestAccessError, match="status"):
        evaluate_classifier_test_once(_run(tmp_path, status="FAILED"), reason="r", requested_by="x", work_dir=tmp_path)


def test_refuses_second_access(tmp_path):
    with pytest.raises(TestAccessError, match="already evaluated"):
        evaluate_classifier_test_once(_run(tmp_path, test_evaluated=True), reason="r", requested_by="x",
                                      work_dir=tmp_path)


def test_requires_reason_and_requester(tmp_path):
    with pytest.raises(ValueError):
        evaluate_classifier_test_once(_run(tmp_path), reason=" ", requested_by="x", work_dir=tmp_path)
    assert not (tmp_path / "test_access_log.jsonl").exists()
