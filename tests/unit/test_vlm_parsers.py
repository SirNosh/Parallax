"""Unit tests for VLM output parsers."""

from __future__ import annotations

import pytest

from parallax.edge.vlm_parsers import (
    normalize_coordinates,
    parse_groundnext_output,
    parse_holo2_output,
)


class TestHolo2Parser:
    def test_tag_format(self):
        raw = "<think>I see the save button</think>\n<click>450, 320</click>\n<confidence>0.85</confidence>"
        result = parse_holo2_output(raw)
        assert result.norm_x == 450.0
        assert result.norm_y == 320.0
        assert result.confidence == 0.85
        assert result.reasoning == "I see the save button"

    def test_json_format(self):
        raw = '{"x": 500, "y": 600, "confidence": 0.92, "reasoning": "Found it"}'
        result = parse_holo2_output(raw)
        assert result.norm_x == 500.0
        assert result.norm_y == 600.0
        assert result.confidence == 0.92
        assert result.reasoning == "Found it"

    def test_bare_coordinates(self):
        raw = "The element is at 750, 400"
        result = parse_holo2_output(raw)
        assert result.norm_x == 750.0
        assert result.norm_y == 400.0
        assert result.confidence == 0.3  # Low confidence for unparseable format

    def test_tag_without_confidence(self):
        raw = "<click>200, 800</click>"
        result = parse_holo2_output(raw)
        assert result.norm_x == 200.0
        assert result.norm_y == 800.0
        assert result.confidence == 0.5  # Default

    def test_unparseable_raises(self):
        with pytest.raises(ValueError, match="Could not parse"):
            parse_holo2_output("no coordinates here")


class TestGroundNextParser:
    def test_tool_call_format(self):
        raw = '<tool_call>\n{"name": "click", "arguments": {"x": 300, "y": 700}}\n</tool_call>'
        result = parse_groundnext_output(raw)
        assert result.norm_x == 300.0
        assert result.norm_y == 700.0

    def test_json_format(self):
        raw = '{"x": 150, "y": 250, "confidence": 0.88}'
        result = parse_groundnext_output(raw)
        assert result.norm_x == 150.0
        assert result.norm_y == 250.0
        assert result.confidence == 0.88

    def test_unparseable_raises(self):
        with pytest.raises(ValueError, match="Could not parse"):
            parse_groundnext_output("no data")


class TestCoordinateNormalization:
    def test_center(self):
        x, y = normalize_coordinates(500, 500, 1920, 1080)
        assert x == 960
        assert y == 540

    def test_origin(self):
        x, y = normalize_coordinates(0, 0, 1920, 1080)
        assert x == 0
        assert y == 0

    def test_max(self):
        x, y = normalize_coordinates(1000, 1000, 1920, 1080)
        assert x == 1919  # Clamped to display_width - 1
        assert y == 1079

    def test_quarter(self):
        x, y = normalize_coordinates(250, 250, 2560, 1440)
        assert x == 640
        assert y == 360

    def test_clamping_above(self):
        # Values above 1000 should be clamped
        x, y = normalize_coordinates(1500, 1500, 1920, 1080)
        assert x == 1919
        assert y == 1079
