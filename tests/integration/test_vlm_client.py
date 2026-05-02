"""Integration tests for VLM client (requires live vLLM server).

These tests are skipped by default. Run with:
    pytest tests/integration/test_vlm_client.py -m integration

Requires vLLM to be running on localhost:8000.
"""

from __future__ import annotations

import pytest

from parallax.edge.vlm_client import Holo2Client, MockVLMClient
from parallax.schemas import DisplayMetadata


def _vllm_available() -> bool:
    try:
        import httpx

        r = httpx.get("http://localhost:8000/v1/models", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


@pytest.fixture
def display():
    return DisplayMetadata(resolution=(1920, 1080), dpi_scale=1.0, monitors=1)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(not _vllm_available(), reason="vLLM server not available")
async def test_holo2_localize(display):
    """Test Holo2 localization with a blank screenshot."""
    from PIL import Image

    from parallax.utils.imaging import image_to_bytes

    client = Holo2Client()
    img = Image.new("RGB", (1920, 1080), color=(200, 200, 200))
    screenshot_bytes = image_to_bytes(img)

    result = await client.localize(
        screenshot_png=screenshot_bytes,
        task="Click the center of the screen",
        display=display,
    )

    assert 0 <= result.x < 1920
    assert 0 <= result.y < 1080
    assert 0.0 <= result.confidence <= 1.0


class TestMockVLMClient:
    @pytest.mark.asyncio
    async def test_localize(self, display):
        client = MockVLMClient(default_x=500, default_y=500, default_confidence=0.9)
        result = await client.localize(b"fake", "test", display)
        assert result.x == 960  # 500/1000 * 1920
        assert result.y == 540  # 500/1000 * 1080
        assert result.confidence == 0.9

    @pytest.mark.asyncio
    async def test_is_done_check(self, display):
        client = MockVLMClient()
        assert await client.is_done_check(b"fake", "done") is True
