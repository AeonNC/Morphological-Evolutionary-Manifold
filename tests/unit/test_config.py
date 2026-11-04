"""Unit tests for configuration management."""
from __future__ import annotations

from pathlib import Path

import pytest

from mem.utils.config import Config, load_config, save_resolved_config


class TestConfig:
    """Test configuration management."""

    def test_default_config(self):
        """Test default configuration."""
        config = Config()
        assert config.seed == 42
        assert config.device == "auto"
        assert config.model.backbone == "resnet50"

    def test_config_to_dict(self):
        """Test config serialization to dict."""
        config = Config()
        data = config.to_dict()
        assert "seed" in data
        assert "model" in data
        assert "training" in data

    def test_config_to_json(self):
        """Test config serialization to JSON."""
        config = Config()
        json_str = config.to_json()
        assert '"seed": 42' in json_str

    def test_config_hash(self):
        """Test config hash computation."""
        config = Config()
        hash1 = config.compute_hash()
        hash2 = config.compute_hash()
        assert hash1 == hash2
        assert len(hash1) == 64  # SHA256

    def test_config_hash_changes(self):
        """Test that config hash changes with different values."""
        config1 = Config(seed=42)
        config2 = Config(seed=43)
        assert config1.compute_hash() != config2.compute_hash()

    def test_load_config_default(self):
        """Test loading default config."""
        config = load_config(None)
        assert isinstance(config, Config)
        assert config.seed == 42

    def test_load_config_from_file(self, tmp_path):
        """Test loading config from YAML file."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("seed: 123\ndevice: cpu\n")
        config = load_config(str(config_file))
        assert config.seed == 123
        assert config.device == "cpu"

    def test_load_config_not_found(self):
        """Test loading non-existent config."""
        with pytest.raises(FileNotFoundError):
            load_config("nonexistent.yaml")

    def test_save_resolved_config(self, tmp_path):
        """Test saving resolved config."""
        config = Config()
        output_file = tmp_path / "resolved_config.json"
        save_resolved_config(config, output_file)
        assert output_file.exists()
        content = output_file.read_text()
        assert '"seed": 42' in content
