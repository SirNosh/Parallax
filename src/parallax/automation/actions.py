"""PyAutoGUI wrapper with safety shim integration."""

from __future__ import annotations

import time

import pyautogui

from parallax.schemas import ActionType
from parallax.utils.logging import get_logger

log = get_logger("actions")

# Disable PyAutoGUI's built-in failsafe pause for our own control
pyautogui.PAUSE = 0.05
pyautogui.FAILSAFE = True  # Move mouse to corner to abort


def execute_action(
    action_type: ActionType,
    x: int | None = None,
    y: int | None = None,
    text_input: str | None = None,
    hotkey_combo: list[str] | None = None,
    scroll_clicks: int = 3,
    action_filter: object | None = None,
) -> bool:
    """Execute an OS-level action via PyAutoGUI.

    Args:
        action_type: The type of action to perform.
        x: Target X coordinate (physical pixels).
        y: Target Y coordinate (physical pixels).
        text_input: Text to type (for TYPE actions).
        hotkey_combo: Key combination (for HOTKEY actions).
        scroll_clicks: Number of scroll clicks (for SCROLL actions).
        action_filter: Optional ActionFilter for safety checks.

    Returns:
        True if action was executed, False if blocked by safety filter.
    """
    # Safety filter check
    if action_filter is not None:
        allowed, reason = action_filter.is_allowed(  # type: ignore[attr-defined]
            action_type=action_type,
            coordinates=(x, y) if x is not None and y is not None else None,
            text_input=text_input,
            hotkey_combo=hotkey_combo,
        )
        if not allowed:
            log.warning("action_blocked", action=action_type.value, reason=reason)
            return False

    log.info(
        "executing_action",
        action=action_type.value,
        x=x,
        y=y,
        text=text_input[:20] if text_input else None,
    )

    if action_type == ActionType.CLICK:
        if x is not None and y is not None:
            pyautogui.click(x, y)
    elif action_type == ActionType.DOUBLE_CLICK:
        if x is not None and y is not None:
            pyautogui.doubleClick(x, y)
    elif action_type == ActionType.RIGHT_CLICK:
        if x is not None and y is not None:
            pyautogui.rightClick(x, y)
    elif action_type == ActionType.TYPE:
        if text_input is not None:
            if x is not None and y is not None:
                pyautogui.click(x, y)
                time.sleep(0.1)
            pyautogui.typewrite(text_input, interval=0.02)
    elif action_type == ActionType.HOTKEY:
        if hotkey_combo:
            pyautogui.hotkey(*hotkey_combo)
    elif action_type == ActionType.SCROLL:
        if x is not None and y is not None:
            pyautogui.scroll(scroll_clicks, x, y)
        else:
            pyautogui.scroll(scroll_clicks)

    return True
