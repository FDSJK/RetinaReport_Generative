import os
import tempfile
from PIL import Image
from src.utils.image_utils import encode_image_base64, load_image


def test_load_image_returns_pil_image():
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        img = Image.new('RGB', (100, 100), color='red')
        img.save(f.name)
        path = f.name
    try:
        result = load_image(path)
        assert isinstance(result, Image.Image)
        assert result.size == (100, 100)
    finally:
        os.unlink(path)


def test_encode_image_base64_returns_string():
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        img = Image.new('RGB', (10, 10), color='blue')
        img.save(f.name)
        path = f.name
    try:
        result = encode_image_base64(path)
        assert isinstance(result, str)
        assert len(result) > 0
    finally:
        os.unlink(path)
