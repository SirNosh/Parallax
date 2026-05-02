"""Unit tests for Pydantic schema roundtrip and validation."""

from __future__ import annotations

import json

import pytest

from parallax.schemas import (
    ActionType,
    CheckpointData,
    DisplayMetadata,
    EscalationReason,
    ExecutionTraceEntry,
    Primitive,
    RiskLevel,
    RoutingDirective,
    TaskLedger,
    WatchdogPayload,
    WatchdogResponse,
)


class TestPrimitiveSchema:
    def test_click_primitive(self):
        p = Primitive(
            step_id=1,
            action_type=ActionType.CLICK,
            target_description="Save button",
            expected_result="File saved",
        )
        assert p.action_type == ActionType.CLICK
        assert p.requires_confirmation is False
        assert p.wait_after_ms == 0

    def test_type_primitive(self):
        p = Primitive(
            step_id=2,
            action_type=ActionType.TYPE,
            target_description="Search box",
            expected_result="Text appears",
            text_input="Hello",
        )
        assert p.text_input == "Hello"

    def test_hotkey_primitive(self):
        p = Primitive(
            step_id=3,
            action_type=ActionType.HOTKEY,
            target_description="Save shortcut",
            expected_result="Save dialog",
            hotkey_combo=["ctrl", "s"],
        )
        assert p.hotkey_combo == ["ctrl", "s"]

    def test_roundtrip_json(self):
        p = Primitive(
            step_id=1,
            action_type=ActionType.CLICK,
            target_description="Button",
            expected_result="Clicked",
            requires_confirmation=True,
            wait_after_ms=500,
        )
        data = p.model_dump_json()
        restored = Primitive.model_validate_json(data)
        assert restored == p


class TestTaskLedger:
    def test_roundtrip(self, sample_task_ledger):
        data = sample_task_ledger.model_dump_json()
        restored = TaskLedger.model_validate_json(data)
        assert restored.macro_intent == sample_task_ledger.macro_intent
        assert len(restored.primitives) == 3

    def test_json_schema_generation(self):
        schema = TaskLedger.model_json_schema()
        assert "properties" in schema
        assert "macro_intent" in schema["properties"]


class TestWatchdogResponse:
    def test_continue_directive(self):
        r = WatchdogResponse(
            directive=RoutingDirective.CONTINUE,
            reasoning="State matches expectations",
        )
        assert r.directive == RoutingDirective.CONTINUE
        assert r.revised_ledger is None

    def test_abort_directive(self):
        r = WatchdogResponse(
            directive=RoutingDirective.ABORT,
            reasoning="Safety critical",
            abort_reason="Payment page detected",
        )
        assert r.abort_reason == "Payment page detected"

    def test_partial_recalculate(self):
        r = WatchdogResponse(
            directive=RoutingDirective.PARTIAL_RECALCULATE,
            reasoning="Step 3 failed",
            completed_steps=2,
            revised_ledger=[
                Primitive(
                    step_id=3,
                    action_type=ActionType.CLICK,
                    target_description="Correct button",
                    expected_result="Dialog opens",
                )
            ],
        )
        assert r.completed_steps == 2
        assert len(r.revised_ledger) == 1

    def test_roundtrip(self):
        r = WatchdogResponse(
            directive=RoutingDirective.WAIT,
            reasoning="Loading",
            estimated_wait_seconds=10,
            completion_indicator="Progress bar disappears",
        )
        data = r.model_dump_json()
        restored = WatchdogResponse.model_validate_json(data)
        assert restored.estimated_wait_seconds == 10


class TestExecutionTraceEntry:
    def test_roundtrip(self, sample_trace_entry):
        data = sample_trace_entry.model_dump_json()
        restored = ExecutionTraceEntry.model_validate_json(data)
        assert restored.coordinates == (960, 540)
        assert restored.confidence == 0.92


class TestWatchdogPayload:
    def test_construction(self, display_metadata, sample_trace_entry, sample_primitives):
        payload = WatchdogPayload(
            macro_intent="Test",
            execution_trace=[sample_trace_entry],
            screenshot_b64="abc123",
            trigger_reason=EscalationReason.BURST_COMPLETE,
            remaining_ledger=sample_primitives,
            display_metadata=display_metadata,
        )
        assert payload.trigger_reason == EscalationReason.BURST_COMPLETE
        assert len(payload.remaining_ledger) == 3


class TestCheckpointData:
    def test_roundtrip(self, display_metadata):
        cp = CheckpointData(
            state="executing",
            macro_intent="Test task",
            remaining_primitives=[],
            execution_trace=[],
            display_metadata=display_metadata,
            burst_count=2,
        )
        data = cp.model_dump_json()
        restored = CheckpointData.model_validate_json(data)
        assert restored.state == "executing"
        assert restored.burst_count == 2
