"""Ledger queue management, burst slicing, trace accumulation, and escalation."""

from __future__ import annotations

from parallax.schemas import (
    EscalationReason,
    ExecutionTraceEntry,
    Primitive,
)
from parallax.utils.logging import get_logger

log = get_logger("burst_manager")


class BurstManager:
    """Manages the TaskLedger queue and accumulated execution traces."""

    def __init__(self, primitives: list[Primitive], burst_size: int = 3) -> None:
        self._queue: list[Primitive] = list(primitives)
        self._burst_size = burst_size
        self._trace: list[ExecutionTraceEntry] = []
        self._current_burst_trace: list[ExecutionTraceEntry] = []

    @property
    def remaining(self) -> list[Primitive]:
        """Remaining primitives in the queue."""
        return list(self._queue)

    @property
    def full_trace(self) -> list[ExecutionTraceEntry]:
        """Complete execution trace across all bursts."""
        return list(self._trace)

    @property
    def current_burst_trace(self) -> list[ExecutionTraceEntry]:
        """Trace entries for the current/last burst only."""
        return list(self._current_burst_trace)

    @property
    def is_empty(self) -> bool:
        """Whether the ledger queue is exhausted."""
        return len(self._queue) == 0

    def pop_burst(self) -> list[Primitive]:
        """Pop the next burst of primitives from the queue.

        Returns up to burst_size primitives.
        """
        burst = self._queue[: self._burst_size]
        self._queue = self._queue[self._burst_size :]
        self._current_burst_trace = []

        log.info(
            "burst_popped",
            burst_size=len(burst),
            remaining=len(self._queue),
            step_ids=[p.step_id for p in burst],
        )

        return burst

    def pop_single(self) -> Primitive | None:
        """Pop the next single primitive."""
        if not self._queue:
            return None
        p = self._queue.pop(0)
        return p

    def append_trace(self, entry: ExecutionTraceEntry) -> None:
        """Append a trace entry for the current burst."""
        self._current_burst_trace.append(entry)
        self._trace.append(entry)

    def apply_partial_recalculate(
        self, completed_steps: int, revised_ledger: list[Primitive]
    ) -> None:
        """Replace failed steps with revised primitives.

        Args:
            completed_steps: Number of steps from the last burst that succeeded.
            revised_ledger: New primitives to replace the failed portion.
        """
        log.info(
            "partial_recalculate",
            completed_steps=completed_steps,
            revised_count=len(revised_ledger),
        )
        # Prepend revised primitives to the front of the queue
        self._queue = revised_ledger + self._queue

    def apply_full_recalculate(self, new_ledger: list[Primitive]) -> None:
        """Flush the entire remaining queue and replace with a new ledger.

        Args:
            new_ledger: Complete new set of primitives from current state.
        """
        old_count = len(self._queue)
        self._queue = list(new_ledger)
        log.info(
            "full_recalculate",
            old_remaining=old_count,
            new_count=len(self._queue),
        )

    def determine_escalation_reason(
        self,
        burst_completed: bool,
        low_confidence: bool = False,
        ui_unstable: bool = False,
        exception: bool = False,
        user_rejected: bool = False,
    ) -> EscalationReason:
        """Determine the reason for escalating to the watchdog."""
        if user_rejected:
            return EscalationReason.USER_REJECTION
        if exception:
            return EscalationReason.EXCEPTION
        if low_confidence:
            return EscalationReason.LOW_CONFIDENCE
        if ui_unstable:
            return EscalationReason.UI_UNSTABLE
        return EscalationReason.BURST_COMPLETE
