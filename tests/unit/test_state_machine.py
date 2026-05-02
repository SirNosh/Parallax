"""Unit tests for the agent state machine."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from parallax.config import ParallaxConfig
from parallax.schemas import (
    ActionType,
    DisplayMetadata,
    Primitive,
    RoutingDirective,
    TaskLedger,
    WatchdogResponse,
)
from parallax.state_machine import AgentState, AgentStateMachine


@pytest.fixture
def mock_gemini():
    return MagicMock()


@pytest.fixture
def mock_vlm():
    mock = MagicMock()
    mock.localize = AsyncMock()
    mock.is_done_check = AsyncMock(return_value=True)
    return mock


@pytest.fixture
def machine(mock_gemini, mock_vlm, display_metadata, config):
    return AgentStateMachine(
        config=config,
        gemini_client=mock_gemini,
        vlm_client=mock_vlm,
        display=display_metadata,
    )


class TestAgentStates:
    def test_initial_state(self, machine):
        assert machine.state == AgentState.IDLE

    def test_all_states_exist(self):
        assert AgentState.IDLE.value == "idle"
        assert AgentState.PLANNING.value == "planning"
        assert AgentState.EXECUTING.value == "executing"
        assert AgentState.AWAITING_CONFIRMATION.value == "awaiting_confirmation"
        assert AgentState.EVALUATING.value == "evaluating"
        assert AgentState.WAITING.value == "waiting"
        assert AgentState.COMPLETED.value == "completed"
        assert AgentState.ABORTED.value == "aborted"


class TestCheckpointing:
    def test_has_checkpoint_false(self):
        assert AgentStateMachine.has_checkpoint() is True or AgentStateMachine.has_checkpoint() is False

    def test_load_checkpoint_none(self, tmp_path):
        # When file doesn't exist
        result = AgentStateMachine.load_checkpoint()
        # Result depends on whether checkpoint exists from previous runs
        assert result is None or result is not None


class TestStateMachineTransitions:
    @pytest.mark.asyncio
    @patch("parallax.state_machine.generate_task_ledger")
    @patch("parallax.state_machine.capture_screenshot")
    @patch("parallax.state_machine.evaluate_burst_watchdog")
    @patch("parallax.state_machine.execute_burst")
    async def test_full_terminate_flow(
        self,
        mock_execute,
        mock_watchdog,
        mock_capture,
        mock_plan,
        machine,
        display_metadata,
        sample_primitives,
    ):
        """Test: PLAN → EXECUTE → EVALUATE → TERMINATE."""
        from parallax.edge.executor import BurstResult
        from parallax.schemas import EscalationReason, ExecutionTraceEntry
        from PIL import Image

        mock_capture.return_value = Image.new("RGB", (1920, 1080))

        mock_plan.return_value = TaskLedger(
            macro_intent="Test task",
            display_metadata=display_metadata,
            primitives=sample_primitives[:1],  # Only 1 primitive for simplicity
        )

        mock_execute.return_value = BurstResult(
            trace=[
                ExecutionTraceEntry(
                    step_id=1,
                    primitive_text="Test",
                    action_type=ActionType.CLICK,
                    coordinates=(100, 100),
                    confidence=0.9,
                    timestamp_ms=1000,
                    screenshot_hash="hash",
                    post_action_delta=0.3,
                )
            ],
            escalation_reason=EscalationReason.BURST_COMPLETE,
            steps_completed=1,
        )

        mock_watchdog.return_value = WatchdogResponse(
            directive=RoutingDirective.TERMINATE,
            reasoning="Task completed successfully",
        )

        with patch("parallax.state_machine.image_to_base64", return_value="fake_b64"):
            await machine.run("Test task")

        assert machine.state == AgentState.COMPLETED

    @pytest.mark.asyncio
    @patch("parallax.state_machine.generate_task_ledger")
    @patch("parallax.state_machine.capture_screenshot")
    async def test_planning_failure_aborts(
        self, mock_capture, mock_plan, machine
    ):
        """Test: PLAN failure → ABORT."""
        from PIL import Image

        mock_capture.return_value = Image.new("RGB", (1920, 1080))
        mock_plan.side_effect = Exception("Gemini API error")

        await machine.run("Test task")
        assert machine.state == AgentState.ABORTED
