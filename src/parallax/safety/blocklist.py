"""Local action filter — blocks dangerous patterns before PyAutoGUI execution."""

from __future__ import annotations

import time

from parallax.schemas import ActionType
from parallax.utils.logging import get_logger

log = get_logger("blocklist")


class ActionFilter:
    """Pre-execution safety filter for PyAutoGUI actions.

    Blocks:
    - Rapid multi-click sequences (>max_clicks_per_second)
    - Forbidden hotkey combinations
    - Password field interactions (heuristic)
    """

    def __init__(
        self,
        max_clicks_per_second: int = 5,
        forbidden_hotkeys: list[list[str]] | None = None,
        enabled: bool = True,
    ) -> None:
        self.max_clicks_per_second = max_clicks_per_second
        self.forbidden_hotkeys: list[tuple[str, ...]] = [
            tuple(k.lower() for k in combo)
            for combo in (forbidden_hotkeys or [["ctrl", "alt", "delete"], ["ctrl", "alt", "del"]])
        ]
        self.enabled = enabled
        self._click_timestamps: list[float] = []

    def is_allowed(
        self,
        action_type: ActionType,
        coordinates: tuple[int, int] | None = None,
        text_input: str | None = None,
        hotkey_combo: list[str] | None = None,
        vlm_reasoning: str | None = None,
    ) -> tuple[bool, str]:
        """Check if an action is safe to execute.

        Returns:
            Tuple of (is_allowed, reason). reason is empty string if allowed.
        """
        if not self.enabled:
            return True, ""

        # Check forbidden hotkeys
        if action_type == ActionType.HOTKEY and hotkey_combo:
            normalized = tuple(k.lower() for k in hotkey_combo)
            if normalized in self.forbidden_hotkeys:
                reason = f"Forbidden hotkey combo: {'+'.join(hotkey_combo)}"
                log.warning("blocked_hotkey", combo=hotkey_combo)
                return False, reason

        # Check rapid click rate
        if action_type in (ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK):
            now = time.monotonic()
            # Prune old timestamps (older than 1 second)
            self._click_timestamps = [t for t in self._click_timestamps if now - t < 1.0]
            if len(self._click_timestamps) >= self.max_clicks_per_second:
                reason = (
                    f"Rapid click rate exceeded: {len(self._click_timestamps)}"
                    f"/{self.max_clicks_per_second} per second"
                )
                log.warning("blocked_rapid_click", count=len(self._click_timestamps))
                return False, reason
            self._click_timestamps.append(now)

        # Password field heuristic
        if vlm_reasoning and "password" in vlm_reasoning.lower():
            reason = "Potential password field interaction detected"
            log.warning("blocked_password_field")
            return False, reason

        return True, ""

    def reset_click_tracker(self) -> None:
        """Reset the click rate tracker."""
        self._click_timestamps.clear()
