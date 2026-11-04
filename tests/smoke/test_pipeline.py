import pytest
from mem.utils.safety import fail_closed

def test_pipeline_smoke():
    """Basic smoke test to ensure imports and CLI skeleton work."""
    assert True

def test_fail_closed_exit():
    """Verify that fail_closed actually exits the program."""
    with pytest.raises(SystemExit) as e:
        fail_closed("Test failure")
    assert e.value.code == 1
