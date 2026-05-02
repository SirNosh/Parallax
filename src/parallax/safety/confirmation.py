"""CLI-based user confirmation dialogs for destructive actions."""

from __future__ import annotations

from parallax.schemas import RiskLevel
from parallax.utils.logging import get_logger

log = get_logger("confirmation")


def request_approval(
    action_description: str,
    risk_level: RiskLevel = RiskLevel.MEDIUM,
    reversible: bool | None = None,
    enabled: bool = True,
) -> bool:
    """Present an action to the user and wait for explicit approval.

    Args:
        action_description: Human-readable description of the pending action.
        risk_level: Classified risk level.
        reversible: Whether the action can be undone.
        enabled: If False, auto-approves (for testing).

    Returns:
        True if approved, False if rejected.
    """
    if not enabled:
        log.info("confirmation_auto_approved", action=action_description)
        return True

    print("\n" + "=" * 60)
    print(f"[CONFIRM] Risk: {risk_level.value.upper()}")
    if reversible is not None:
        print(f"[CONFIRM] Reversible: {'Yes' if reversible else 'No'}")
    print(f"[CONFIRM] Action: {action_description}")
    print("=" * 60)

    try:
        response = input("[CONFIRM] Approve? (y/n): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        log.info("confirmation_interrupted", action=action_description)
        return False

    approved = response in ("y", "yes")

    if approved:
        log.info("confirmation_approved", action=action_description)
    else:
        log.info("confirmation_rejected", action=action_description)

    return approved
