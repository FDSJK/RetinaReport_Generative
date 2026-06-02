import os
import pytest
import tempfile
from src.utils.config import load_config


def test_load_config_returns_dict():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write("vision:\n  provider: cloud\n")
        path = f.name
    try:
        config = load_config(path)
        assert isinstance(config, dict)
        assert config["vision"]["provider"] == "cloud"
    finally:
        os.unlink(path)


def test_load_config_default_path_exists():
    config = load_config()
    assert "vision" in config
    assert "report" in config
