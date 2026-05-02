"""Unit tests for PyAutoGUI action wrapper."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from parallax.automation.actions import execute_action
from parallax.safety.blocklist import ActionFilter
from parallax.schemas import ActionType


class TestExecuteAction:
    @patch("parallax.automation.actions.pyautogui")
    def test_click_action(self, mock_pyautogui):
        result = execute_action(ActionType.CLICK, x=100, y=200)
        assert result is True
        mock_pyautogui.click.assert_called_once_with(100, 200)

    @patch("parallax.automation.actions.pyautogui")
    def test_double_click(self, mock_pyautogui):
        result = execute_action(ActionType.DOUBLE_CLICK, x=100, y=200)
        assert result is True
        mock_pyautogui.doubleClick.assert_called_once_with(100, 200)

    @patch("parallax.automation.actions.pyautogui")
    def test_right_click(self, mock_pyautogui):
        result = execute_action(ActionType.RIGHT_CLICK, x=100, y=200)
        assert result is True
        mock_pyautogui.rightClick.assert_called_once_with(100, 200)

    @patch("parallax.automation.actions.pyautogui")
    def test_type_action(self, mock_pyautogui):
        result = execute_action(ActionType.TYPE, x=100, y=200, text_input="hello")
        assert result is True
        mock_pyautogui.click.assert_called_once()
        mock_pyautogui.typewrite.assert_called_once_with("hello", interval=0.02)

    @patch("parallax.automation.actions.pyautogui")
    def test_hotkey_action(self, mock_pyautogui):
        result = execute_action(ActionType.HOTKEY, hotkey_combo=["ctrl", "s"])
        assert result is True
        mock_pyautogui.hotkey.assert_called_once_with("ctrl", "s")

    @patch("parallax.automation.actions.pyautogui")
    def test_scroll_action(self, mock_pyautogui):
        result = execute_action(ActionType.SCROLL, x=100, y=200, scroll_clicks=5)
        assert result is True
        mock_pyautogui.scroll.assert_called_once_with(5, 100, 200)

    @patch("parallax.automation.actions.pyautogui")
    def test_blocked_by_filter(self, mock_pyautogui):
        af = ActionFilter(forbidden_hotkeys=[["ctrl", "alt", "delete"]])
        result = execute_action(
            ActionType.HOTKEY,
            hotkey_combo=["ctrl", "alt", "delete"],
            action_filter=af,
        )
        assert result is False
        mock_pyautogui.hotkey.assert_not_called()
