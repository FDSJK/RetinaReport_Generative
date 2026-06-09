import base64
import io
import os
from PIL import Image


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def encode_image_base64(path: str) -> str:
    img = load_image(path)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def compress_image(src: str, dest_dir: str, max_width: int = 600) -> str:
    name = os.path.basename(src)
    stem, _ = os.path.splitext(name)
    dest = os.path.join(dest_dir, f"{stem}_compressed.jpg")
    os.makedirs(dest_dir, exist_ok=True)
    img = load_image(src)
    if img.width > max_width:
        ratio = max_width / img.width
        new_height = int(img.height * ratio)
        img = img.resize((max_width, new_height), Image.LANCZOS)
    img.save(dest, format="JPEG", quality=85)
    return dest
