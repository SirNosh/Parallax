"""Unit tests for the action blocklist safety filter."""

from __future__ import annotations

import time

import pytest

from parallax.safety.blocklist import ActionFilter
from parallax.schemas import ActionType


class TestActionFilter:
    def test_allows_normal_click(self):
        af = ActionFilter()
        allowed, reason = af.is_allowed(ActionType.CLICK, coordinates=(100, 200))
        assert allowed is True
        assert reason == ""

    def test_blocks_forbidden_hotkey(self):
        af = ActionFilter()
        allowed, reason = af.is_allowed(
            ActionType.HOTKEY, hotkey_combo=["ctrl", "alt", "delete"]
        )
        assert allowed is False
        assert "Forbidden hotkey" in reason

    def test_blocks_ctrl_alt_del_variant(self):
        af = ActionFilter()
        allowed, reason = af.is_allowed(
            ActionType.HOTKEY, hotkey_combo=["ctrl", "alt", "del"]
        )
        assert allowed is False

    def test_allows_safe_hotkey(self):
        af = ActionFilter()
        allowed, reason = af.is_allowed(
            ActionType.HOTKEY, hotkey_combo=["ctrl", "s"]
        )
        assert allowed is True

    def test_blocks_rapid_clicks(self):
        af = ActionFilter(max_clicks_per_second=3)
        # First 3 clicks should be allowed
        for _ in range(3):
            allowed, _ = af.is_allowed(ActionType.CLICK, coordinates=(100, 200))
            assert allowed is True
        # 4th should be blocked
        allowed, reason = af.is_allowed(ActionType.CLICK, coordinates=(100, 200))
        assert allowed is False
        assert "Rapid click" in reason

    def test_click_rate_resets_over_time(self):
        af = ActionFilter(max_clicks_per_second=2)
        af.is_allowed(ActionType.CLICK, coordinates=(100, 200))
        af.is_allowed(ActionType.CLICK, coordinates=(100, 200))
        # Manually clear old timestamps (simulating time passing)
        af._click_timestamps = []
        allowed, _ = af.is_allowed(ActionType.CLICK, coordinates=(100, 200))
        assert allowed is True

    def test_blocks_password_field(self):
        af = ActionFilter()
        allowed, reason = af.is_allowed(
            ActionType.CLICK,
            coordinates=(100, 200),
            vlm_reasoning="I see a password input field",
        )
        assert allowed is False
        assert "password" in reason.lower()

    def test_disabled_filter_allows_all(self):
        af = ActionFilter(enabled=False)
        allowed, _ = af.is_allowed(
            ActionType.HOTKEY, hotkey_combo=["ctrl", "alt", "delete"]
        )
        assert allowed is True

    def test_reset_click_tracker(self):
        af = ActionFilter(max_clicks_per_second=1)
        af.is_allowed(ActionType.CLICK, coordinates=(100, 200))
        af.reset_click_tracker()
        allowed, _ = af.is_allowed(ActionType.CLICK, coordinates=(100, 200))
        assert allowed is True

    def test_custom_forbidden_hotkeys(self):
        af = ActionFilter(forbidden_hotkeys=[["alt", "f4"]])
        allowed, _ = af.is_allowed(
            ActionType.HOTKEY, hotkey_combo=["alt", "f4"]
        )
        assert allowed is False
        # Default ctrl+alt+delete should now be allowed since we overrode the list
        allowed, _ = af.is_allowed(
            ActionType.HOTKEY, hotkey_combo=["ctrl", "alt", "delete"]
        )
        assert allowed is True
