"""Wait-for-ready stability checks and WAIT-directive polling."""

from __future__ import annotations

import asyncio

from PIL import Image

from parallax.automation.screen import capture_screenshot, pixel_delta
from parallax.utils.logging import get_logger

log = get_logger("wait")


async def wait_for_ui_stable(
    region: tuple[int, int, int, int] | None = None,
    interval_ms: int = 200,
    timeout_ms: int = 10000,
    threshold: float = 0.01,
) -> bool:
    """Wait until the UI stabilizes (pixel delta below threshold).

    Captures two screenshots `interval_ms` apart and checks if the
    pixel delta in the given region is below threshold.

    Args:
        region: (left, top, right, bottom) region to check, or None for full screen.
        interval_ms: Milliseconds between comparison screenshots.
        timeout_ms: Maximum wait time in milliseconds.
        threshold: Pixel delta threshold for stability.

    Returns:
        True if UI stabilized within timeout, False otherwise.
    """
    elapsed = 0
    check_interval = 500  # ms between retry attempts

    while elapsed < timeout_ms:
        img_a = capture_screenshot()
        await asyncio.sleep(interval_ms / 1000.0)
        img_b = capture_screenshot()

        delta = pixel_delta(img_a, img_b, region)
        log.debug("stability_check", delta=delta, threshold=threshold, elapsed_ms=elapsed)

        if delta < threshold:
            return True

        await asyncio.sleep(check_interval / 1000.0)
        elapsed += interval_ms + check_interval

    log.warning("ui_stability_timeout", elapsed_ms=elapsed, timeout_ms=timeout_ms)
    return False


async def wait_for_completion(
    vlm_is_done_fn,  # type: ignore[type-arg]
    completion_indicator: str,
    poll_interval_s: int = 5,
    max_timeout_s: int = 120,
) -> bool:
    """Poll screenshots until a completion indicator is satisfied.

    Used for WAIT routing directives from the watchdog.

    Args:
        vlm_is_done_fn: Async callable(screenshot_bytes, indicator) -> bool.
        completion_indicator: Text description of what "done" looks like.
        poll_interval_s: Seconds between polls.
        max_timeout_s: Maximum wait time in seconds.

    Returns:
        True if completion detected, False if timed out.
    """
    elapsed = 0

    while elapsed < max_timeout_s:
        screenshot = capture_screenshot()
        from parallax.utils.imaging import image_to_bytes

        screenshot_bytes = image_to_bytes(screenshot)

        is_done = await vlm_is_done_fn(screenshot_bytes, completion_indicator)
        if is_done:
            log.info("completion_detected", indicator=completion_indicator, elapsed_s=elapsed)
            return True

        log.debug("waiting_for_completion", indicator=completion_indicator, elapsed_s=elapsed)
        await asyncio.sleep(poll_interval_s)
        elapsed += poll_interval_s

    log.warning("wait_timeout", indicator=completion_indicator, max_timeout_s=max_timeout_s)
    return False
