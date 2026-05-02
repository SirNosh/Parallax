"""Unit tests for screen capture and pixel-delta computation."""

from __future__ import annotations

import pytest
from PIL import Image

from parallax.automation.screen import pixel_delta


class TestPixelDelta:
    def test_identical_images(self, blank_image):
        delta = pixel_delta(blank_image, blank_image)
        assert delta == 0.0

    def test_opposite_images(self, blank_image, dark_image):
        delta = pixel_delta(blank_image, dark_image)
        assert delta == pytest.approx(1.0, abs=0.01)

    def test_half_difference(self):
        img_a = Image.new("RGB", (100, 100), color=(128, 128, 128))
        img_b = Image.new("RGB", (100, 100), color=(0, 0, 0))
        delta = pixel_delta(img_a, img_b)
        # 128/255 ≈ 0.502
        assert 0.49 < delta < 0.51

    def test_with_region(self, blank_image, dark_image):
        # Create a composite image: left half white, right half white
        composite = Image.new("RGB", (100, 100), color=(255, 255, 255))
        # Compare against dark image but only in a small region
        delta = pixel_delta(composite, dark_image, region=(0, 0, 50, 50))
        assert delta == pytest.approx(1.0, abs=0.01)

    def test_identical_with_region(self, blank_image):
        delta = pixel_delta(blank_image, blank_image, region=(10, 10, 50, 50))
        assert delta == 0.0
