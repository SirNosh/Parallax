"""Screenshot capture, pixel-delta computation, and thumbnail cropping."""

from __future__ import annotations

import numpy as np
from PIL import Image

from parallax.utils.imaging import crop_thumbnail, image_hash, image_to_base64, resize_longest_edge


def capture_screenshot() -> Image.Image:
    """Capture the full desktop screenshot at native resolution.

    DPI awareness must be set before calling this (done in parallax.__init__).
    """
    import pyautogui

    return pyautogui.screenshot()  # type: ignore[return-value]


def pixel_delta(
    img_a: Image.Image,
    img_b: Image.Image,
    region: tuple[int, int, int, int] | None = None,
) -> float:
    """Compute mean absolute pixel difference between two images.

    Args:
        img_a: First image.
        img_b: Second image.
        region: Optional (left, top, right, bottom) crop box.

    Returns:
        Float in [0.0, 1.0] where 0.0 = identical, 1.0 = maximum difference.
    """
    a = img_a
    b = img_b
    if region:
        a = a.crop(region)
        b = b.crop(region)

    arr_a = np.array(a, dtype=np.float32)
    arr_b = np.array(b, dtype=np.float32)

    # Handle size mismatch by resizing b to match a
    if arr_a.shape != arr_b.shape:
        b_resized = b.resize((a.width, a.height), Image.LANCZOS)
        arr_b = np.array(b_resized, dtype=np.float32)

    return float(np.mean(np.abs(arr_a - arr_b)) / 255.0)


def capture_with_metadata(max_dim: int = 1280) -> tuple[Image.Image, Image.Image, str]:
    """Capture screenshot and return (full_res, resized, hash).

    Args:
        max_dim: Maximum dimension for the resized copy (sent to VLM).

    Returns:
        Tuple of (full resolution image, resized image, SHA-256 hash of full image).
    """
    full = capture_screenshot()
    resized = resize_longest_edge(full, max_dim)
    h = image_hash(full)
    return full, resized, h


def make_thumbnail_b64(
    img: Image.Image, x: int, y: int, radius: int = 64
) -> str:
    """Crop a thumbnail around (x, y) and return as base64."""
    thumb = crop_thumbnail(img, x, y, radius)
    return image_to_base64(thumb)
