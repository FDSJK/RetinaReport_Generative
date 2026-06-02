import base64
import io
from PIL import Image


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def encode_image_base64(path: str) -> str:
    img = load_image(path)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
