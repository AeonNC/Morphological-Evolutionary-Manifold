"""Fail-closed gates of the post-hoc output dump (no model needed)."""
import json

import pytest

from mem.training.dump_outputs import DumpError, dump_run_outputs


def test_test_split_refused(tmp_path):
    with pytest.raises(DumpError, match="not permitted"):
        dump_run_outputs(tmp_path, "test", repo_root=tmp_path)


def test_unfinished_run_refused(tmp_path):
    (tmp_path / "run_manifest.json").write_text(json.dumps({"status": "FAILED", "config": {}}))
    with pytest.raises(DumpError, match="COMPLETED_VAL"):
        dump_run_outputs(tmp_path, "val", repo_root=tmp_path)
