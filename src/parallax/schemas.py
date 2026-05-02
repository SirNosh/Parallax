"""Shared Pydantic data contracts for all Parallax components."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ActionType(str, Enum):
    """Supported OS-level action types."""

    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    TYPE = "type"
    HOTKEY = "hotkey"
    SCROLL = "scroll"


class DisplayMetadata(BaseModel):
    """Physical display properties for coordinate normalization."""

    resolution: tuple[int, int]  # Physical pixels (e.g., 2560x1440)
    dpi_scale: float  # e.g., 1.25
    monitors: int


class Primitive(BaseModel):
    """A single discrete UI sub-task from the Task Ledger."""

    step_id: int
    action_type: ActionType
    target_description: str
    expected_result: str
    requires_confirmation: bool = False
    wait_after_ms: int = 0
    text_input: str | None = None  # For TYPE actions
    hotkey_combo: list[str] | None = None  # For HOTKEY actions


class TaskLedger(BaseModel):
    """Orchestrator output: intent decomposed into primitives."""

    macro_intent: str
    ledger_version: int = 1
    display_metadata: DisplayMetadata
    primitives: list[Primitive]


class ExecutionTraceEntry(BaseModel):
    """Record of a single executed primitive."""

    step_id: int
    primitive_text: str
    action_type: ActionType
    coordinates: tuple[int, int] | None = None
    confidence: float
    timestamp_ms: int
    screenshot_hash: str
    thumbnail_b64: str | None = None
    post_action_delta: float


class RoutingDirective(str, Enum):
    """Watchdog routing decisions."""

    CONTINUE = "CONTINUE"
    WAIT = "WAIT"
    CONFIRM = "CONFIRM"
    PARTIAL_RECALCULATE = "PARTIAL_RECALCULATE"
    FULL_RECALCULATE = "FULL_RECALCULATE"
    TERMINATE = "TERMINATE"
    ABORT = "ABORT"


class RiskLevel(str, Enum):
    """Risk classification for destructive actions."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class WatchdogResponse(BaseModel):
    """Structured response from the cloud watchdog."""

    directive: RoutingDirective
    reasoning: str
    completed_steps: int | None = None
    revised_ledger: list[Primitive] | None = None
    estimated_wait_seconds: int | None = None
    completion_indicator: str | None = None
    action_description: str | None = None
    risk_level: RiskLevel | None = None
    reversible: bool | None = None
    abort_reason: str | None = None


class EscalationReason(str, Enum):
    """Why the edge escalated to the cloud watchdog."""

    BURST_COMPLETE = "burst_complete"
    LOW_CONFIDENCE = "low_confidence"
    UI_UNSTABLE = "ui_unstable"
    EXCEPTION = "exception"
    USER_REJECTION = "user_rejection"


class WatchdogPayload(BaseModel):
    """Payload sent from edge to cloud watchdog for evaluation."""

    macro_intent: str
    execution_trace: list[ExecutionTraceEntry]
    screenshot_b64: str
    trigger_reason: EscalationReason
    remaining_ledger: list[Primitive]
    display_metadata: DisplayMetadata


class CheckpointData(BaseModel):
    """Serialized agent state for crash recovery."""

    state: str
    macro_intent: str
    remaining_primitives: list[Primitive]
    execution_trace: list[ExecutionTraceEntry]
    display_metadata: DisplayMetadata
    burst_count: int = 0
    full_recalculate_count: int = 0
    partial_recalculate_counts: dict[int, int] = Field(default_factory=dict)
