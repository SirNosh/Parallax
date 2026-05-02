"""Unit tests for burst manager."""

from __future__ import annotations

import pytest

from parallax.edge.burst_manager import BurstManager
from parallax.schemas import (
    ActionType,
    EscalationReason,
    ExecutionTraceEntry,
    Primitive,
)


def _make_primitives(n: int) -> list[Primitive]:
    return [
        Primitive(
            step_id=i + 1,
            action_type=ActionType.CLICK,
            target_description=f"Element {i + 1}",
            expected_result=f"Result {i + 1}",
        )
        for i in range(n)
    ]


class TestBurstManager:
    def test_pop_burst(self):
        bm = BurstManager(_make_primitives(7), burst_size=3)
        burst1 = bm.pop_burst()
        assert len(burst1) == 3
        assert burst1[0].step_id == 1
        assert len(bm.remaining) == 4

        burst2 = bm.pop_burst()
        assert len(burst2) == 3
        assert len(bm.remaining) == 1

        burst3 = bm.pop_burst()
        assert len(burst3) == 1
        assert bm.is_empty

    def test_pop_single(self):
        bm = BurstManager(_make_primitives(2), burst_size=3)
        p = bm.pop_single()
        assert p is not None
        assert p.step_id == 1
        p2 = bm.pop_single()
        assert p2 is not None
        assert p2.step_id == 2
        assert bm.pop_single() is None

    def test_append_trace(self):
        bm = BurstManager(_make_primitives(3))
        entry = ExecutionTraceEntry(
            step_id=1,
            primitive_text="Element 1",
            action_type=ActionType.CLICK,
            coordinates=(100, 200),
            confidence=0.9,
            timestamp_ms=1000,
            screenshot_hash="abc",
            post_action_delta=0.5,
        )
        bm.append_trace(entry)
        assert len(bm.full_trace) == 1
        assert len(bm.current_burst_trace) == 1

    def test_burst_resets_current_trace(self):
        bm = BurstManager(_make_primitives(6), burst_size=3)
        entry = ExecutionTraceEntry(
            step_id=1,
            primitive_text="E1",
            action_type=ActionType.CLICK,
            confidence=0.9,
            timestamp_ms=1000,
            screenshot_hash="abc",
            post_action_delta=0.5,
        )
        bm.append_trace(entry)
        assert len(bm.current_burst_trace) == 1

        bm.pop_burst()  # Should reset current burst trace
        assert len(bm.current_burst_trace) == 0
        assert len(bm.full_trace) == 1  # Full trace preserved

    def test_partial_recalculate(self):
        bm = BurstManager(_make_primitives(5), burst_size=3)
        bm.pop_burst()  # Remove first 3
        assert len(bm.remaining) == 2

        revised = _make_primitives(2)
        bm.apply_partial_recalculate(completed_steps=2, revised_ledger=revised)
        assert len(bm.remaining) == 4  # 2 revised + 2 original remaining

    def test_full_recalculate(self):
        bm = BurstManager(_make_primitives(5), burst_size=3)
        bm.pop_burst()
        new_ledger = _make_primitives(3)
        bm.apply_full_recalculate(new_ledger)
        assert len(bm.remaining) == 3

    def test_is_empty(self):
        bm = BurstManager([], burst_size=3)
        assert bm.is_empty is True

        bm2 = BurstManager(_make_primitives(1))
        assert bm2.is_empty is False

    def test_escalation_reasons(self):
        bm = BurstManager([])
        assert bm.determine_escalation_reason(True) == EscalationReason.BURST_COMPLETE
        assert bm.determine_escalation_reason(False, low_confidence=True) == EscalationReason.LOW_CONFIDENCE
        assert bm.determine_escalation_reason(False, ui_unstable=True) == EscalationReason.UI_UNSTABLE
        assert bm.determine_escalation_reason(False, exception=True) == EscalationReason.EXCEPTION
        assert bm.determine_escalation_reason(False, user_rejected=True) == EscalationReason.USER_REJECTION
