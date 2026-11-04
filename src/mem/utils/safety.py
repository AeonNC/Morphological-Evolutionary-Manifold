# MEM Safety Utilities
import logging

def fail_closed(reason: str, artifact_path: str = None):
    """
    Triggers a non-zero exit and logs a failure artifact.
    """
    logging.error(f"CRITICAL FAILURE: {reason}")
    if artifact_path:
        logging.error(f"Failure artifact logged to: {artifact_path}")

    # In a real system, we would write a JSON artifact here
    print(f"SYSTEM FAIL-CLOSED: {reason}")
    import sys
    sys.exit(1)

def log_degraded_mode(reason: str):
    logging.warning(f"SYSTEM RUNNING IN DEGRADED MODE: {reason}")
    print(f"WARNING: Degraded mode active: {reason}")
