"""Image utilities: base64 encoding, hashing, cropping, resizing."""

from __future__ import annotations

import base64
import hashlib
import io

from PIL import Image


def image_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    """Convert a PIL Image to raw bytes."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def image_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL Image as a base64 string."""
    return base64.b64encode(image_to_bytes(img, fmt)).decode("ascii")


def base64_to_image(b64: str) -> Image.Image:
    """Decode a base64 string back to a PIL Image."""
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def image_hash(img: Image.Image) -> str:
    """SHA-256 hash of the image bytes (PNG-encoded)."""
    return hashlib.sha256(image_to_bytes(img)).hexdigest()


def crop_thumbnail(
    img: Image.Image,
    center_x: int,
    center_y: int,
    radius: int = 64,
) -> Image.Image:
    """Crop a square thumbnail around (center_x, center_y)."""
    left = max(0, center_x - radius)
    top = max(0, center_y - radius)
    right = min(img.width, center_x + radius)
    bottom = min(img.height, center_y + radius)
    return img.crop((left, top, right, bottom))


def resize_longest_edge(img: Image.Image, max_dim: int) -> Image.Image:
    """Resize image so the longest edge is at most max_dim pixels.

    Preserves aspect ratio. Returns unchanged image if already within bounds.
    """
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    scale = max_dim / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return img.resize((new_w, new_h), Image.LANCZOS)
