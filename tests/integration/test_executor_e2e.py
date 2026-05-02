"""End-to-end executor test with MockVLMClient and mocked PyAutoGUI.

This test exercises the full 10-step micro-execution cycle without
requiring a live VLM or real screen interactions.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from PIL import Image

from parallax.edge.executor import execute_burst
from parallax.edge.vlm_client import MockVLMClient, VLMResult
from parallax.safety.blocklist import ActionFilter
from parallax.schemas import ActionType, DisplayMetadata, EscalationReason, Primitive


@pytest.fixture
def display():
    return DisplayMetadata(resolution=(1920, 1080), dpi_scale=1.0, monitors=1)


@pytest.fixture
def primitives():
    return [
        Primitive(
            step_id=1,
            action_type=ActionType.CLICK,
            target_description="Test button",
            expected_result="Button clicked",
        ),
        Primitive(
            step_id=2,
            action_type=ActionType.TYPE,
            target_description="Text field",
            expected_result="Text entered",
            text_input="hello",
        ),
    ]


@pytest.mark.asyncio
@patch("parallax.edge.executor.capture_screenshot")
@patch("parallax.automation.actions.pyautogui")
@patch("parallax.edge.executor.wait_for_ui_stable", return_value=True)
async def test_successful_burst(mock_wait, mock_pyautogui, mock_capture, primitives, display):
    """Full burst executes all primitives successfully."""
    # Return different images for pre/post screenshots
    img_pre = Image.new("RGB", (1920, 1080), color=(200, 200, 200))
    img_post = Image.new("RGB", (1920, 1080), color=(180, 180, 180))
    mock_capture.side_effect = [img_pre, img_post, img_pre, img_post]

    vlm = MockVLMClient(default_confidence=0.9)
    action_filter = ActionFilter(enabled=False)

    result = await execute_burst(
        primitives=primitives,
        vlm_client=vlm,
        display=display,
        action_filter=action_filter,
        confidence_threshold=0.7,
        post_action_wait_ms=10,  # Speed up test
    )

    assert result.steps_completed == 2
    assert result.escalation_reason == EscalationReason.BURST_COMPLETE
    assert len(result.trace) == 2
    assert result.aborted is False


@pytest.mark.asyncio
@patch("parallax.edge.executor.capture_screenshot")
@patch("parallax.automation.actions.pyautogui")
@patch("parallax.edge.executor.wait_for_ui_stable", return_value=True)
async def test_low_confidence_aborts(mock_wait, mock_pyautogui, mock_capture, display):
    """Burst aborts when VLM confidence is below threshold."""
    img = Image.new("RGB", (1920, 1080), color=(200, 200, 200))
    mock_capture.return_value = img

    vlm = MockVLMClient(default_confidence=0.3)  # Below 0.7 threshold
    action_filter = ActionFilter(enabled=False)

    primitives = [
        Primitive(
            step_id=1,
            action_type=ActionType.CLICK,
            target_description="Button",
            expected_result="Clicked",
        ),
    ]

    result = await execute_burst(
        primitives=primitives,
        vlm_client=vlm,
        display=display,
        action_filter=action_filter,
        confidence_threshold=0.7,
    )

    assert result.escalation_reason == EscalationReason.LOW_CONFIDENCE
    assert result.steps_completed == 0
    assert result.aborted is True


@pytest.mark.asyncio
@patch("parallax.edge.executor.capture_screenshot")
@patch("parallax.automation.actions.pyautogui")
@patch("parallax.edge.executor.wait_for_ui_stable", return_value=False)
async def test_ui_unstable_aborts(mock_wait, mock_pyautogui, mock_capture, display):
    """Burst aborts when UI stability check fails."""
    img = Image.new("RGB", (1920, 1080), color=(200, 200, 200))
    mock_capture.return_value = img

    vlm = MockVLMClient(default_confidence=0.9)
    action_filter = ActionFilter(enabled=False)

    primitives = [
        Primitive(
            step_id=1,
            action_type=ActionType.CLICK,
            target_description="Button",
            expected_result="Clicked",
        ),
    ]

    result = await execute_burst(
        primitives=primitives,
        vlm_client=vlm,
        display=display,
        action_filter=action_filter,
    )

    assert result.escalation_reason == EscalationReason.UI_UNSTABLE
    assert result.aborted is True
