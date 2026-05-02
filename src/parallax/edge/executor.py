"""10-step micro-execution cycle for a burst of primitives."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from parallax.automation.actions import execute_action
from parallax.automation.screen import capture_screenshot, make_thumbnail_b64, pixel_delta
from parallax.automation.wait import wait_for_ui_stable
from parallax.edge.vlm_client import VLMClient, VLMResult
from parallax.schemas import (
    ActionType,
    DisplayMetadata,
    EscalationReason,
    ExecutionTraceEntry,
    Primitive,
)
from parallax.safety.blocklist import ActionFilter
from parallax.safety.confirmation import request_approval
from parallax.utils.imaging import image_hash, image_to_bytes
from parallax.utils.logging import get_logger

log = get_logger("executor")


@dataclass
class BurstResult:
    """Result of executing a burst of primitives."""

    trace: list[ExecutionTraceEntry]
    escalation_reason: EscalationReason
    steps_completed: int
    aborted: bool = False


async def execute_burst(
    primitives: list[Primitive],
    vlm_client: VLMClient,
    display: DisplayMetadata,
    action_filter: ActionFilter,
    confidence_threshold: float = 0.7,
    post_action_wait_ms: int = 300,
    wait_ready_interval_ms: int = 200,
    wait_ready_timeout_ms: int = 10000,
    pixel_delta_threshold: float = 0.01,
    confirmation_enabled: bool = True,
) -> BurstResult:
    """Execute a burst of primitives through the 10-step micro-execution cycle.

    Args:
        primitives: List of primitives to execute in order.
        vlm_client: VLM client for coordinate grounding.
        display: Current display metadata.
        action_filter: Safety filter for blocking dangerous actions.
        confidence_threshold: Minimum VLM confidence to proceed.
        post_action_wait_ms: Wait time after action before verification.
        wait_ready_interval_ms: Interval for UI stability checks.
        wait_ready_timeout_ms: Timeout for UI stability.
        pixel_delta_threshold: Threshold for pixel-delta stability.
        confirmation_enabled: Whether to prompt for destructive actions.

    Returns:
        BurstResult with trace entries and escalation reason.
    """
    trace: list[ExecutionTraceEntry] = []
    steps_completed = 0

    for primitive in primitives:
        log.info(
            "executing_step",
            step_id=primitive.step_id,
            action=primitive.action_type.value,
            target=primitive.target_description,
        )

        try:
            # Step 1: State Capture
            screenshot_t_i = capture_screenshot()

            # Step 2: Ledger Pop — already done (primitive is the popped item)

            # Step 3: Confirmation Gate
            if primitive.requires_confirmation and confirmation_enabled:
                approved = request_approval(
                    action_description=(
                        f"Step {primitive.step_id}: {primitive.action_type.value} — "
                        f"{primitive.target_description}\n"
                        f"Expected: {primitive.expected_result}"
                    ),
                    enabled=confirmation_enabled,
                )
                if not approved:
                    log.info("user_rejected_step", step_id=primitive.step_id)
                    return BurstResult(
                        trace=trace,
                        escalation_reason=EscalationReason.USER_REJECTION,
                        steps_completed=steps_completed,
                        aborted=True,
                    )

            # Step 4: Inference
            screenshot_bytes = image_to_bytes(screenshot_t_i)
            vlm_result: VLMResult = await vlm_client.localize(
                screenshot_png=screenshot_bytes,
                task=primitive.target_description,
                display=display,
            )

            # Step 5: Coordinate Regression — done by VLM client
            x, y = vlm_result.x, vlm_result.y
            confidence = vlm_result.confidence

            log.info(
                "vlm_result",
                step_id=primitive.step_id,
                x=x,
                y=y,
                confidence=confidence,
            )

            # Step 6: Confidence Check
            if confidence < confidence_threshold:
                log.warning(
                    "low_confidence",
                    step_id=primitive.step_id,
                    confidence=confidence,
                    threshold=confidence_threshold,
                )
                # Log the failed step in trace before aborting
                entry = ExecutionTraceEntry(
                    step_id=primitive.step_id,
                    primitive_text=primitive.target_description,
                    action_type=primitive.action_type,
                    coordinates=(x, y),
                    confidence=confidence,
                    timestamp_ms=int(time.time() * 1000),
                    screenshot_hash=image_hash(screenshot_t_i),
                    thumbnail_b64=make_thumbnail_b64(screenshot_t_i, x, y),
                    post_action_delta=0.0,
                )
                trace.append(entry)

                return BurstResult(
                    trace=trace,
                    escalation_reason=EscalationReason.LOW_CONFIDENCE,
                    steps_completed=steps_completed,
                    aborted=True,
                )

            # Step 7: Wait-for-Ready
            # Check stability in a region around the target
            radius = 100
            region = (
                max(0, x - radius),
                max(0, y - radius),
                min(display.resolution[0], x + radius),
                min(display.resolution[1], y + radius),
            )
            stable = await wait_for_ui_stable(
                region=region,
                interval_ms=wait_ready_interval_ms,
                timeout_ms=wait_ready_timeout_ms,
                threshold=pixel_delta_threshold,
            )
            if not stable:
                log.warning("ui_unstable", step_id=primitive.step_id)
                entry = ExecutionTraceEntry(
                    step_id=primitive.step_id,
                    primitive_text=primitive.target_description,
                    action_type=primitive.action_type,
                    coordinates=(x, y),
                    confidence=confidence,
                    timestamp_ms=int(time.time() * 1000),
                    screenshot_hash=image_hash(screenshot_t_i),
                    thumbnail_b64=make_thumbnail_b64(screenshot_t_i, x, y),
                    post_action_delta=0.0,
                )
                trace.append(entry)

                return BurstResult(
                    trace=trace,
                    escalation_reason=EscalationReason.UI_UNSTABLE,
                    steps_completed=steps_completed,
                    aborted=True,
                )

            # Step 8: Hardware Interrupt
            executed = execute_action(
                action_type=primitive.action_type,
                x=x,
                y=y,
                text_input=primitive.text_input,
                hotkey_combo=primitive.hotkey_combo,
                action_filter=action_filter,
            )
            if not executed:
                log.warning("action_blocked_by_filter", step_id=primitive.step_id)
                return BurstResult(
                    trace=trace,
                    escalation_reason=EscalationReason.EXCEPTION,
                    steps_completed=steps_completed,
                    aborted=True,
                )

            # Wait for the action to take effect
            effective_wait = max(post_action_wait_ms, primitive.wait_after_ms)
            await asyncio.sleep(effective_wait / 1000.0)

            # Step 9: Post-Action Verify
            screenshot_t_i1 = capture_screenshot()
            delta = pixel_delta(screenshot_t_i, screenshot_t_i1, region)
            if delta == 0.0:
                log.warning(
                    "zero_delta_after_action",
                    step_id=primitive.step_id,
                    msg="Click may have missed target",
                )

            # Step 10: Trace Log
            entry = ExecutionTraceEntry(
                step_id=primitive.step_id,
                primitive_text=primitive.target_description,
                action_type=primitive.action_type,
                coordinates=(x, y),
                confidence=confidence,
                timestamp_ms=int(time.time() * 1000),
                screenshot_hash=image_hash(screenshot_t_i),
                thumbnail_b64=make_thumbnail_b64(screenshot_t_i, x, y),
                post_action_delta=delta,
            )
            trace.append(entry)
            steps_completed += 1

            log.info(
                "step_completed",
                step_id=primitive.step_id,
                delta=delta,
                confidence=confidence,
            )

        except Exception as e:
            log.error("step_exception", step_id=primitive.step_id, error=str(e))
            return BurstResult(
                trace=trace,
                escalation_reason=EscalationReason.EXCEPTION,
                steps_completed=steps_completed,
                aborted=True,
            )

    return BurstResult(
        trace=trace,
        escalation_reason=EscalationReason.BURST_COMPLETE,
        steps_completed=steps_completed,
    )
