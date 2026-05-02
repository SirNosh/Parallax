"""Parse VLM output into normalized coordinates and confidence scores."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from parallax.utils.logging import get_logger

log = get_logger("vlm_parsers")


@dataclass
class ParsedVLMOutput:
    """Raw parsed output before coordinate normalization."""

    norm_x: float  # 0–1000 normalized X
    norm_y: float  # 0–1000 normalized Y
    confidence: float  # 0.0–1.0
    reasoning: str | None = None


def parse_holo2_output(raw: str) -> ParsedVLMOutput:
    """Parse Holo2-4B output format.

    Expected format (from structured prompting):
    ```
    <think>reasoning here</think>
    <click>x, y</click>
    <confidence>0.85</confidence>
    ```

    Or JSON-style:
    ```json
    {"x": 450, "y": 320, "confidence": 0.85, "reasoning": "..."}
    ```
    """
    # Try structured tag format first
    reasoning = None
    think_match = re.search(r"<think>(.*?)</think>", raw, re.DOTALL)
    if think_match:
        reasoning = think_match.group(1).strip()

    click_match = re.search(r"<click>\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*</click>", raw)
    conf_match = re.search(r"<confidence>\s*(\d+(?:\.\d+)?)\s*</confidence>", raw)

    if click_match:
        x = float(click_match.group(1))
        y = float(click_match.group(2))
        confidence = float(conf_match.group(1)) if conf_match else 0.5
        return ParsedVLMOutput(norm_x=x, norm_y=y, confidence=confidence, reasoning=reasoning)

    # Try JSON format
    json_match = re.search(r"\{[^}]*\"x\"\s*:\s*\d+[^}]*\}", raw, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            return ParsedVLMOutput(
                norm_x=float(data["x"]),
                norm_y=float(data["y"]),
                confidence=float(data.get("confidence", 0.5)),
                reasoning=data.get("reasoning"),
            )
        except (json.JSONDecodeError, KeyError) as e:
            log.warning("holo2_json_parse_error", error=str(e))

    # Try bare coordinate pattern: "450, 320"
    bare_match = re.search(r"(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)", raw)
    if bare_match:
        return ParsedVLMOutput(
            norm_x=float(bare_match.group(1)),
            norm_y=float(bare_match.group(2)),
            confidence=0.3,  # Low confidence for unparseable format
            reasoning=reasoning,
        )

    raise ValueError(f"Could not parse Holo2 output: {raw[:200]}")


def parse_groundnext_output(raw: str) -> ParsedVLMOutput:
    """Parse GroundNext-3B output format.

    Expected format (tool_call style):
    ```
    <tool_call>
    {"name": "click", "arguments": {"x": 450, "y": 320}}
    </tool_call>
    ```

    Or with confidence:
    ```json
    {"x": 450, "y": 320, "confidence": 0.9}
    ```
    """
    # Try tool_call format
    tool_match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw, re.DOTALL)
    if tool_match:
        try:
            data = json.loads(tool_match.group(1))
            args = data.get("arguments", data)
            return ParsedVLMOutput(
                norm_x=float(args["x"]),
                norm_y=float(args["y"]),
                confidence=float(args.get("confidence", 0.5)),
                reasoning=None,
            )
        except (json.JSONDecodeError, KeyError) as e:
            log.warning("groundnext_tool_call_parse_error", error=str(e))

    # Try plain JSON
    json_match = re.search(r"\{[^}]*\"x\"\s*:\s*\d+[^}]*\}", raw, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            return ParsedVLMOutput(
                norm_x=float(data["x"]),
                norm_y=float(data["y"]),
                confidence=float(data.get("confidence", 0.5)),
                reasoning=data.get("reasoning"),
            )
        except (json.JSONDecodeError, KeyError) as e:
            log.warning("groundnext_json_parse_error", error=str(e))

    # Try bare coordinate pattern
    bare_match = re.search(r"(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)", raw)
    if bare_match:
        return ParsedVLMOutput(
            norm_x=float(bare_match.group(1)),
            norm_y=float(bare_match.group(2)),
            confidence=0.3,
            reasoning=None,
        )

    raise ValueError(f"Could not parse GroundNext output: {raw[:200]}")


def normalize_coordinates(
    norm_x: float,
    norm_y: float,
    display_width: int,
    display_height: int,
) -> tuple[int, int]:
    """Convert 0–1000 normalized VLM coordinates to physical pixel coordinates.

    Args:
        norm_x: Normalized X (0–1000).
        norm_y: Normalized Y (0–1000).
        display_width: Physical pixel width.
        display_height: Physical pixel height.

    Returns:
        (x, y) in physical pixels.
    """
    x = int((norm_x / 1000.0) * display_width)
    y = int((norm_y / 1000.0) * display_height)
    # Clamp to display bounds
    x = max(0, min(x, display_width - 1))
    y = max(0, min(y, display_height - 1))
    return x, y
