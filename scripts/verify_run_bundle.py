"""Verify a MEM run bundle (zip or directory) from the review app; exits non-zero on any mismatch.

    python scripts/verify_run_bundle.py run_ab12cd34ef56.zip
"""
import json
import sys

from mem.app.run_artifacts import RunBundleError, verify_bundle

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: verify_run_bundle.py BUNDLE.zip|BUNDLE_DIR")
    try:
        print(json.dumps(verify_bundle(sys.argv[1]), indent=1))
    except (RunBundleError, OSError, ValueError, KeyError) as e:
        print(f"BUNDLE INVALID: {e}", file=sys.stderr)
        sys.exit(1)
