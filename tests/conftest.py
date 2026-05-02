"""Shared test fixtures."""

from __future__ import annotations

import pytest
from PIL import Image

from parallax.config import ParallaxConfig
from parallax.schemas import (
    ActionType,
    DisplayMetadata,
    ExecutionTraceEntry,
    Primitive,
    TaskLedger,
)


@pytest.fixture
def display_metadata() -> DisplayMetadata:
    return DisplayMetadata(resolution=(1920, 1080), dpi_scale=1.0, monitors=1)


@pytest.fixture
def sample_primitives() -> list[Primitive]:
    return [
        Primitive(
            step_id=1,
            action_type=ActionType.CLICK,
            target_description="Notepad icon on desktop",
            expected_result="Notepad opens",
            wait_after_ms=2000,
        ),
        Primitive(
            step_id=2,
            action_type=ActionType.TYPE,
            target_description="Text area in Notepad",
            expected_result="Text appears in Notepad",
            text_input="Hello World",
        ),
        Primitive(
            step_id=3,
            action_type=ActionType.HOTKEY,
            target_description="Save dialog",
            expected_result="Save dialog opens",
            hotkey_combo=["ctrl", "s"],
        ),
    ]


@pytest.fixture
def sample_task_ledger(display_metadata, sample_primitives) -> TaskLedger:
    return TaskLedger(
        macro_intent="Open Notepad and type Hello World",
        display_metadata=display_metadata,
        primitives=sample_primitives,
    )


@pytest.fixture
def sample_trace_entry() -> ExecutionTraceEntry:
    return ExecutionTraceEntry(
        step_id=1,
        primitive_text="Notepad icon on desktop",
        action_type=ActionType.CLICK,
        coordinates=(960, 540),
        confidence=0.92,
        timestamp_ms=1709654321000,
        screenshot_hash="abc123",
        thumbnail_b64=None,
        post_action_delta=0.34,
    )


@pytest.fixture
def blank_image() -> Image.Image:
    """A 100x100 white image for testing."""
    return Image.new("RGB", (100, 100), color=(255, 255, 255))


@pytest.fixture
def dark_image() -> Image.Image:
    """A 100x100 black image for testing."""
    return Image.new("RGB", (100, 100), color=(0, 0, 0))


@pytest.fixture
def config() -> ParallaxConfig:
    return ParallaxConfig()
