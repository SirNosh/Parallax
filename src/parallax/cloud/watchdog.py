"""Phase 3: Execution trace + screenshot → WatchdogResponse via Gemini."""

from __future__ import annotations

from parallax.cloud.gemini_client import GeminiClient
from parallax.cloud.prompts import WATCHDOG_SYSTEM_PROMPT, get_watchdog_response_schema
from parallax.schemas import WatchdogPayload, WatchdogResponse
from parallax.utils.logging import get_logger

log = get_logger("watchdog")


async def evaluate_burst(
    client: GeminiClient,
    payload: WatchdogPayload,
) -> WatchdogResponse:
    """Send execution trace to the cloud watchdog for evaluation.

    Args:
        client: Initialized GeminiClient.
        payload: Complete watchdog payload with trace, screenshot, and context.

    Returns:
        Validated WatchdogResponse with routing directive.
    """
    import base64

    # Prepare the text portion of the payload (everything except the screenshot)
    trace_summary = []
    for entry in payload.execution_trace:
        trace_summary.append(
            f"  Step {entry.step_id}: {entry.action_type.value} "
            f"at ({entry.coordinates}) conf={entry.confidence:.2f} "
            f"delta={entry.post_action_delta:.3f} — {entry.primitive_text}"
        )

    remaining_summary = []
    for p in payload.remaining_ledger:
        remaining_summary.append(
            f"  Step {p.step_id}: {p.action_type.value} — {p.target_description}"
        )

    prompt = (
        f"Macro-intent: {payload.macro_intent}\n"
        f"Trigger reason: {payload.trigger_reason.value}\n\n"
        f"Execution trace:\n" + "\n".join(trace_summary) + "\n\n"
        f"Remaining ledger ({len(payload.remaining_ledger)} steps):\n"
        + "\n".join(remaining_summary)
        + "\n\n"
        f"Display: {payload.display_metadata.resolution[0]}x"
        f"{payload.display_metadata.resolution[1]} "
        f"@ {payload.display_metadata.dpi_scale}x DPI\n\n"
        "Evaluate the current screenshot against the execution trace and "
        "return a WatchdogResponse JSON with your routing directive."
    )

    log.info(
        "watchdog_evaluating",
        trigger=payload.trigger_reason.value,
        trace_steps=len(payload.execution_trace),
        remaining_steps=len(payload.remaining_ledger),
    )

    # Decode screenshot from base64 for the API
    screenshot_bytes = base64.b64decode(payload.screenshot_b64)

    raw_json = await client.generate_with_image(
        system_prompt=WATCHDOG_SYSTEM_PROMPT,
        text_prompt=prompt,
        image_bytes=screenshot_bytes,
        json_schema=get_watchdog_response_schema(),
    )

    response = WatchdogResponse.model_validate_json(raw_json)

    log.info(
        "watchdog_response",
        directive=response.directive.value,
        reasoning=response.reasoning[:100],
    )

    return response
