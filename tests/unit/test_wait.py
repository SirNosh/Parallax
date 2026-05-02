"""Unit tests for wait-for-ready and WAIT-directive polling."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from parallax.automation.wait import wait_for_completion, wait_for_ui_stable


class TestWaitForUIStable:
    @pytest.mark.asyncio
    @patch("parallax.automation.wait.capture_screenshot")
    async def test_stable_ui_returns_true(self, mock_capture):
        # Return identical screenshots → delta = 0
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        mock_capture.return_value = img

        result = await wait_for_ui_stable(
            interval_ms=50,
            timeout_ms=500,
            threshold=0.01,
        )
        assert result is True

    @pytest.mark.asyncio
    @patch("parallax.automation.wait.capture_screenshot")
    async def test_unstable_ui_returns_false(self, mock_capture):
        # Alternate between white and black → high delta
        call_count = 0

        def alternating():
            nonlocal call_count
            call_count += 1
            if call_count % 2 == 0:
                return Image.new("RGB", (100, 100), color=(0, 0, 0))
            return Image.new("RGB", (100, 100), color=(255, 255, 255))

        mock_capture.side_effect = alternating

        result = await wait_for_ui_stable(
            interval_ms=50,
            timeout_ms=300,
            threshold=0.01,
        )
        assert result is False


class TestWaitForCompletion:
    @pytest.mark.asyncio
    async def test_immediate_done(self):
        vlm_fn = AsyncMock(return_value=True)

        result = await wait_for_completion(
            vlm_is_done_fn=vlm_fn,
            completion_indicator="Dialog closed",
            poll_interval_s=1,
            max_timeout_s=5,
        )
        assert result is True
        vlm_fn.assert_called_once()

    @pytest.mark.asyncio
    async def test_timeout(self):
        vlm_fn = AsyncMock(return_value=False)

        with patch("parallax.automation.wait.capture_screenshot") as mock_cap:
            mock_cap.return_value = Image.new("RGB", (10, 10))
            result = await wait_for_completion(
                vlm_is_done_fn=vlm_fn,
                completion_indicator="Progress bar gone",
                poll_interval_s=1,
                max_timeout_s=2,
            )
        assert result is False
