"""Debug the release gate BLOCKED status."""
from pathlib import Path
import tempfile
import yaml

from mem.cli.synthetic import run_synthetic_representation, verify_synthetic_run

config = {
    "model": {"backbone": "tiny_cnn", "embedding_dim": 64, "projection_dim": 64, "use_gla": False, "dropout": 0.1},
    "data": {"num_samples": 30, "num_classes": 5, "image_size": 64, "missing_label_ratio": 0.1},
    "training": {"epochs": 1, "batch_size": 8, "learning_rate": 0.001, "weight_decay": 0.0001, "warmup_epochs": 1, "patience": 3, "grad_clip": 1.0, "amp": False},
    "tasks": {"morphology": {"enabled": True, "num_classes": 5, "loss_weight": 0.5}},
    "supcon": {"enabled": False},
}

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    config_path = tmp / "test_config.yaml"
    config_path.write_text(yaml.dump(config))
    run_dir = run_synthetic_representation(config_path=config_path, output_dir=tmp / "outputs", seed=42, device="cpu")
    print("RUN DIR:", run_dir)
    report = verify_synthetic_run(run_dir)
    print("STATUS:", report["status"])
    print("ERRORS:")
    for e in report["errors"]:
        print("  -", e)
    print("WARNINGS:")
    for w in report["warnings"]:
        print("  -", w)
    print("CHECKS:")
    for name, chk in report["checks"].items():
        print(f"  {name}: passed={chk['passed']}  detail={chk.get('detail','')}")
