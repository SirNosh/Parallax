"""Phase 1: Intent + screenshot → TaskLedger via Gemini."""

from __future__ import annotations

from parallax.cloud.gemini_client import GeminiClient
from parallax.cloud.prompts import ORCHESTRATOR_SYSTEM_PROMPT, get_task_ledger_schema
from parallax.schemas import DisplayMetadata, TaskLedger
from parallax.utils.imaging import image_to_bytes
from parallax.utils.logging import get_logger

from PIL import Image

log = get_logger("orchestrator")


async def generate_task_ledger(
    client: GeminiClient,
    intent: str,
    screenshot: Image.Image,
    display: DisplayMetadata,
) -> TaskLedger:
    """Decompose a user intent into a TaskLedger of primitives.

    Args:
        client: Initialized GeminiClient.
        intent: The user's high-level instruction.
        screenshot: T_0 desktop screenshot.
        display: Current display metadata.

    Returns:
        Validated TaskLedger with primitives.
    """
    screenshot_bytes = image_to_bytes(screenshot)

    prompt = (
        f"User intent: {intent}\n\n"
        f"Display metadata:\n"
        f"- Resolution: {display.resolution[0]}x{display.resolution[1]}\n"
        f"- DPI scale: {display.dpi_scale}\n"
        f"- Monitors: {display.monitors}\n\n"
        "Analyze the screenshot and decompose this intent into a sequence of "
        "atomic UI primitives. Return a TaskLedger JSON."
    )

    log.info("generating_task_ledger", intent=intent)

    raw_json = await client.generate_with_image(
        system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
        text_prompt=prompt,
        image_bytes=screenshot_bytes,
        json_schema=get_task_ledger_schema(),
    )

    ledger = TaskLedger.model_validate_json(raw_json)

    log.info(
        "task_ledger_generated",
        primitives=len(ledger.primitives),
        macro_intent=ledger.macro_intent,
    )

    return ledger
