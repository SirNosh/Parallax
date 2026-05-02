"""Destructive-action taxonomy and classification."""

from __future__ import annotations

from parallax.schemas import ActionType, Primitive, RiskLevel

# Keywords in target_description that indicate destructive actions
_DESTRUCTIVE_KEYWORDS: dict[RiskLevel, list[str]] = {
    RiskLevel.CRITICAL: [
        "delete permanently",
        "format drive",
        "factory reset",
        "erase all",
        "drop table",
        "rm -rf",
        "system restore",
    ],
    RiskLevel.HIGH: [
        "delete",
        "remove",
        "uninstall",
        "send email",
        "send message",
        "submit payment",
        "purchase",
        "checkout",
        "transfer funds",
        "sign out",
        "log out",
        "shutdown",
        "restart",
    ],
    RiskLevel.MEDIUM: [
        "save",
        "overwrite",
        "replace",
        "rename",
        "move",
        "close without saving",
        "discard changes",
    ],
}

# Hotkey combos that are inherently destructive
_DESTRUCTIVE_HOTKEYS: dict[tuple[str, ...], RiskLevel] = {
    ("ctrl", "alt", "delete"): RiskLevel.CRITICAL,
    ("ctrl", "alt", "del"): RiskLevel.CRITICAL,
    ("alt", "f4"): RiskLevel.HIGH,
    ("ctrl", "shift", "delete"): RiskLevel.HIGH,
    ("ctrl", "w"): RiskLevel.MEDIUM,
}


def classify_primitive(primitive: Primitive) -> RiskLevel:
    """Classify a primitive's risk level based on its content.

    Returns the highest applicable risk level.
    """
    desc_lower = primitive.target_description.lower()
    expected_lower = primitive.expected_result.lower()
    combined = f"{desc_lower} {expected_lower}"

    highest = RiskLevel.LOW

    # Check text against taxonomy
    for level in [RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MEDIUM]:
        for keyword in _DESTRUCTIVE_KEYWORDS[level]:
            if keyword in combined:
                if _risk_rank(level) > _risk_rank(highest):
                    highest = level

    # Check hotkey combos
    if primitive.action_type == ActionType.HOTKEY and primitive.hotkey_combo:
        combo_key = tuple(k.lower() for k in primitive.hotkey_combo)
        if combo_key in _DESTRUCTIVE_HOTKEYS:
            level = _DESTRUCTIVE_HOTKEYS[combo_key]
            if _risk_rank(level) > _risk_rank(highest):
                highest = level

    return highest


def should_require_confirmation(primitive: Primitive) -> bool:
    """Determine if a primitive should require user confirmation."""
    risk = classify_primitive(primitive)
    return risk in (RiskLevel.HIGH, RiskLevel.CRITICAL)


def _risk_rank(level: RiskLevel) -> int:
    """Numeric rank for comparison."""
    return {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2, RiskLevel.CRITICAL: 3}[
        level
    ]
