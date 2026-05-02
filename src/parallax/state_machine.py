"""Core orchestration FSM with checkpointing and iteration guards."""

from __future__ import annotations

import json
import os
from enum import Enum
from pathlib import Path

from parallax.automation.screen import capture_screenshot, capture_with_metadata
from parallax.automation.wait import wait_for_completion
from parallax.cloud.gemini_client import GeminiClient
from parallax.cloud.orchestrator import generate_task_ledger
from parallax.cloud.watchdog import evaluate_burst as evaluate_burst_watchdog
from parallax.config import ParallaxConfig
from parallax.edge.burst_manager import BurstManager
from parallax.edge.executor import execute_burst
from parallax.edge.vlm_client import VLMClient
from parallax.safety.blocklist import ActionFilter
from parallax.safety.confirmation import request_approval
from parallax.safety.rollback import RollbackManager
from parallax.schemas import (
    CheckpointData,
    DisplayMetadata,
    EscalationReason,
    RiskLevel,
    RoutingDirective,
    WatchdogPayload,
)
from parallax.utils.imaging import image_to_base64, image_to_bytes
from parallax.utils.logging import get_logger

log = get_logger("state_machine")

_CHECKPOINT_PATH = Path(os.environ.get("LOCALAPPDATA", ".")) / "parallax" / "checkpoint.json"


class AgentState(str, Enum):
    IDLE = "idle"
    PLANNING = "planning"
    EXECUTING = "executing"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    EVALUATING = "evaluating"
    WAITING = "waiting"
    COMPLETED = "completed"
    ABORTED = "aborted"


class AgentStateMachine:
    """Main FSM orchestrating the plan-execute-evaluate loop.

    Checkpoints state after every transition for crash recovery.
    Enforces iteration guards to prevent infinite loops.
    """

    def __init__(
        self,
        config: ParallaxConfig,
        gemini_client: GeminiClient,
        vlm_client: VLMClient,
        display: DisplayMetadata,
    ) -> None:
        self._config = config
        self._gemini = gemini_client
        self._vlm = vlm_client
        self._display = display
        self._state = AgentState.IDLE
        self._burst_manager: BurstManager | None = None
        self._macro_intent: str = ""
        self._burst_count = 0
        self._full_recalculate_count = 0
        self._partial_counts: dict[int, int] = {}  # step_id -> count
        self._action_filter = ActionFilter(
            max_clicks_per_second=config.safety.max_clicks_per_second,
            forbidden_hotkeys=config.safety.forbidden_hotkeys,
            enabled=config.safety.enable_blocklist,
        )
        self._rollback = RollbackManager() if config.safety.enable_rollback else None

    @property
    def state(self) -> AgentState:
        return self._state

    def _transition(self, new_state: AgentState) -> None:
        """Transition to a new state, log it, and checkpoint."""
        old = self._state
        self._state = new_state
        log.info("state_transition", old=old.value, new=new_state.value)
        self._checkpoint()

    def _checkpoint(self) -> None:
        """Persist current state to disk for crash recovery."""
        data = CheckpointData(
            state=self._state.value,
            macro_intent=self._macro_intent,
            remaining_primitives=(
                self._burst_manager.remaining if self._burst_manager else []
            ),
            execution_trace=(
                self._burst_manager.full_trace if self._burst_manager else []
            ),
            display_metadata=self._display,
            burst_count=self._burst_count,
            full_recalculate_count=self._full_recalculate_count,
            partial_recalculate_counts=self._partial_counts,
        )

        _CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CHECKPOINT_PATH.write_text(data.model_dump_json(indent=2))

    @staticmethod
    def has_checkpoint() -> bool:
        """Check if a checkpoint file exists from a previous crash."""
        return _CHECKPOINT_PATH.exists()

    @staticmethod
    def load_checkpoint() -> CheckpointData | None:
        """Load checkpoint data if it exists."""
        if not _CHECKPOINT_PATH.exists():
            return None
        try:
            raw = _CHECKPOINT_PATH.read_text()
            return CheckpointData.model_validate_json(raw)
        except Exception as e:
            log.warning("checkpoint_load_failed", error=str(e))
            return None

    @staticmethod
    def clear_checkpoint() -> None:
        """Remove checkpoint file after successful completion."""
        if _CHECKPOINT_PATH.exists():
            _CHECKPOINT_PATH.unlink()

    async def run(self, intent: str, resume: CheckpointData | None = None) -> None:
        """Run the full plan-execute-evaluate loop.

        Args:
            intent: The user's macro-intent.
            resume: Optional checkpoint data for crash recovery.
        """
        self._macro_intent = intent

        if resume:
            log.info("resuming_from_checkpoint", state=resume.state)
            self._burst_count = resume.burst_count
            self._full_recalculate_count = resume.full_recalculate_count
            self._partial_counts = resume.partial_recalculate_counts
            self._burst_manager = BurstManager(
                resume.remaining_primitives, self._config.general.burst_size
            )
            # Restore trace
            for entry in resume.execution_trace:
                self._burst_manager.append_trace(entry)

            if resume.state in (AgentState.EXECUTING.value, AgentState.EVALUATING.value):
                self._state = AgentState.EXECUTING
            else:
                self._state = AgentState.PLANNING
        else:
            self._transition(AgentState.PLANNING)

        # Main loop
        while self._state not in (AgentState.COMPLETED, AgentState.ABORTED):
            if self._state == AgentState.PLANNING:
                await self._phase_planning()
            elif self._state == AgentState.EXECUTING:
                await self._phase_executing()
            elif self._state == AgentState.EVALUATING:
                await self._phase_evaluating()
            elif self._state == AgentState.WAITING:
                await self._phase_waiting()
            elif self._state == AgentState.AWAITING_CONFIRMATION:
                await self._phase_confirmation()

        # Cleanup
        if self._state == AgentState.COMPLETED:
            self.clear_checkpoint()
            if self._rollback:
                self._rollback.cleanup()
            print(f"\n[DONE] Task completed: {self._macro_intent}")
        elif self._state == AgentState.ABORTED:
            if self._rollback:
                restored = self._rollback.restore_all()
                if restored:
                    print(f"\n[ROLLBACK] Restored {restored} file(s)")
            print(f"\n[ABORTED] Task aborted: {self._macro_intent}")

    async def _phase_planning(self) -> None:
        """Phase 1: Generate TaskLedger from intent + screenshot."""
        log.info("phase_planning", intent=self._macro_intent)

        screenshot = capture_screenshot()
        try:
            ledger = await generate_task_ledger(
                self._gemini, self._macro_intent, screenshot, self._display
            )
        except Exception as e:
            log.error("planning_failed", error=str(e))
            self._transition(AgentState.ABORTED)
            return

        self._burst_manager = BurstManager(
            ledger.primitives, self._config.general.burst_size
        )
        print(f"\n[PLAN] Generated {len(ledger.primitives)} steps for: {ledger.macro_intent}")
        for p in ledger.primitives:
            flag = " [CONFIRM]" if p.requires_confirmation else ""
            print(f"  {p.step_id}. [{p.action_type.value}] {p.target_description}{flag}")

        self._transition(AgentState.EXECUTING)

    async def _phase_executing(self) -> None:
        """Phase 2: Execute next burst of primitives."""
        if self._burst_manager is None or self._burst_manager.is_empty:
            # No more primitives — evaluate final state
            self._transition(AgentState.EVALUATING)
            return

        # Iteration guard: max bursts
        if self._burst_count >= self._config.general.max_bursts:
            log.error("max_bursts_exceeded", count=self._burst_count)
            print(f"\n[GUARD] Maximum burst count ({self._config.general.max_bursts}) reached.")
            self._transition(AgentState.ABORTED)
            return

        burst = self._burst_manager.pop_burst()
        self._burst_count += 1

        log.info("executing_burst", burst_num=self._burst_count, steps=len(burst))
        print(f"\n[BURST {self._burst_count}] Executing {len(burst)} step(s)...")

        result = await execute_burst(
            primitives=burst,
            vlm_client=self._vlm,
            display=self._display,
            action_filter=self._action_filter,
            confidence_threshold=self._config.edge.confidence_threshold,
            post_action_wait_ms=self._config.automation.post_action_wait_ms,
            wait_ready_interval_ms=self._config.automation.wait_ready_interval_ms,
            wait_ready_timeout_ms=self._config.automation.wait_ready_timeout_ms,
            pixel_delta_threshold=self._config.automation.pixel_delta_threshold,
            confirmation_enabled=self._config.safety.enable_confirmation,
        )

        # Record trace
        for entry in result.trace:
            self._burst_manager.append_trace(entry)

        # Escalate to watchdog
        self._transition(AgentState.EVALUATING)

    async def _phase_evaluating(self) -> None:
        """Phase 3: Send trace to watchdog for evaluation."""
        if self._burst_manager is None:
            self._transition(AgentState.ABORTED)
            return

        screenshot = capture_screenshot()
        screenshot_b64 = image_to_base64(screenshot)

        # Determine escalation reason from the last burst
        trace = self._burst_manager.current_burst_trace
        reason = EscalationReason.BURST_COMPLETE
        if trace:
            last = trace[-1]
            if last.confidence < self._config.edge.confidence_threshold:
                reason = EscalationReason.LOW_CONFIDENCE

        payload = WatchdogPayload(
            macro_intent=self._macro_intent,
            execution_trace=self._burst_manager.current_burst_trace,
            screenshot_b64=screenshot_b64,
            trigger_reason=reason,
            remaining_ledger=self._burst_manager.remaining,
            display_metadata=self._display,
        )

        log.info("evaluating_burst", trigger=reason.value)

        try:
            response = await evaluate_burst_watchdog(self._gemini, payload)
        except Exception as e:
            log.error("watchdog_failed", error=str(e))
            self._transition(AgentState.ABORTED)
            return

        directive = response.directive
        log.info("watchdog_directive", directive=directive.value, reasoning=response.reasoning[:80])
        print(f"  [WATCHDOG] {directive.value}: {response.reasoning[:100]}")

        if directive == RoutingDirective.CONTINUE:
            if self._burst_manager.is_empty:
                self._transition(AgentState.COMPLETED)
            else:
                self._transition(AgentState.EXECUTING)

        elif directive == RoutingDirective.TERMINATE:
            self._transition(AgentState.COMPLETED)

        elif directive == RoutingDirective.ABORT:
            print(f"\n[ABORT] {response.abort_reason}")
            self._transition(AgentState.ABORTED)

        elif directive == RoutingDirective.WAIT:
            self._wait_seconds = response.estimated_wait_seconds or 5
            self._completion_indicator = response.completion_indicator or ""
            self._transition(AgentState.WAITING)

        elif directive == RoutingDirective.CONFIRM:
            self._pending_action_desc = response.action_description or "Unknown action"
            self._pending_risk = response.risk_level or RiskLevel.MEDIUM
            self._pending_reversible = response.reversible
            self._transition(AgentState.AWAITING_CONFIRMATION)

        elif directive == RoutingDirective.PARTIAL_RECALCULATE:
            completed = response.completed_steps or 0
            # Iteration guard
            current_step = trace[-1].step_id if trace else 0
            self._partial_counts[current_step] = self._partial_counts.get(current_step, 0) + 1
            if self._partial_counts[current_step] > self._config.general.max_partial_per_step:
                log.error("max_partial_recalculates", step_id=current_step)
                print(f"\n[GUARD] Max partial recalculates for step {current_step}")
                self._transition(AgentState.ABORTED)
                return

            if response.revised_ledger:
                self._burst_manager.apply_partial_recalculate(completed, response.revised_ledger)
            self._transition(AgentState.EXECUTING)

        elif directive == RoutingDirective.FULL_RECALCULATE:
            self._full_recalculate_count += 1
            if self._full_recalculate_count > self._config.general.max_full_recalculates:
                log.error("max_full_recalculates", count=self._full_recalculate_count)
                print(f"\n[GUARD] Max full recalculates ({self._config.general.max_full_recalculates}) reached")
                self._transition(AgentState.ABORTED)
                return

            if response.revised_ledger:
                self._burst_manager.apply_full_recalculate(response.revised_ledger)
            else:
                # Re-plan from scratch
                self._transition(AgentState.PLANNING)
                return
            self._transition(AgentState.EXECUTING)

    async def _phase_waiting(self) -> None:
        """Handle WAIT directive: poll until completion indicator is met."""
        indicator = getattr(self, "_completion_indicator", "")
        poll_interval = self._config.watchdog.wait_poll_interval_s
        max_timeout = self._config.watchdog.wait_max_timeout_s

        log.info("waiting", indicator=indicator, max_timeout_s=max_timeout)
        print(f"  [WAIT] Waiting for: {indicator} (max {max_timeout}s)")

        done = await wait_for_completion(
            vlm_is_done_fn=self._vlm.is_done_check,
            completion_indicator=indicator,
            poll_interval_s=poll_interval,
            max_timeout_s=max_timeout,
        )

        if done:
            self._transition(AgentState.EXECUTING)
        else:
            # Timeout — re-evaluate
            self._transition(AgentState.EVALUATING)

    async def _phase_confirmation(self) -> None:
        """Handle CONFIRM directive: present action to user."""
        desc = getattr(self, "_pending_action_desc", "Unknown action")
        risk = getattr(self, "_pending_risk", RiskLevel.MEDIUM)
        reversible = getattr(self, "_pending_reversible", None)

        approved = request_approval(
            action_description=desc,
            risk_level=risk,
            reversible=reversible,
            enabled=self._config.safety.enable_confirmation,
        )

        if approved:
            self._transition(AgentState.EXECUTING)
        else:
            # User rejected — trigger recalculation
            self._transition(AgentState.EVALUATING)
