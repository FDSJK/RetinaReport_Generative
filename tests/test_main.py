import sys
import tempfile
import os
import json
from unittest.mock import patch, MagicMock


def test_main_module_importable():
    import main
    assert hasattr(main, "main")


def test_main_function_exists():
    import main
    assert callable(main.main)


def test_parse_args_returns_namespace():
    import main
    with patch.object(sys, "argv", [
        "main.py",
        "--od", "/tmp/od.jpg",
        "--os", "/tmp/os.jpg",
        "--detection", "/tmp/detection.json",
        "--mode", "auto"
    ]):
        args = main.parse_args()
        assert args.od == "/tmp/od.jpg"
        assert args.os == "/tmp/os.jpg"
        assert args.detection == "/tmp/detection.json"
        assert args.mode == "auto"


def test_parse_args_default_mode():
    import main
    with patch.object(sys, "argv", [
        "main.py",
        "--od", "/tmp/od.jpg"
    ]):
        args = main.parse_args()
        assert args.mode == "auto"


def test_validate_args_missing_images():
    import main
    from argparse import Namespace
    args = Namespace(od=None, os=None, detection=None, mode="auto", output="report.pdf", config=None)
    valid, error = main.validate_args(args)
    assert not valid
    assert "至少需要提供" in error


def test_validate_args_with_od_only():
    import main
    from argparse import Namespace
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        od_path = f.name
    try:
        args = Namespace(od=od_path, os=None, detection=None, mode="auto", output="report.pdf", config=None)
        valid, error = main.validate_args(args)
        assert valid
        assert error == ""
    finally:
        os.unlink(od_path)


def test_validate_args_unsupported_mode():
    import main
    from argparse import Namespace
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        od_path = f.name
    try:
        args = Namespace(od=od_path, os=None, detection=None, mode="invalid_mode", output="report.pdf", config=None)
        valid, error = main.validate_args(args)
        assert not valid
        assert "模式" in error
    finally:
        os.unlink(od_path)
