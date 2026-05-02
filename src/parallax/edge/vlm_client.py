"""VLM Client protocol and implementations for Holo2 and GroundNext."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Protocol

from openai import AsyncOpenAI

from parallax.edge.vlm_parsers import (
    normalize_coordinates,
    parse_groundnext_output,
    parse_holo2_output,
)
from parallax.schemas import DisplayMetadata
from parallax.utils.logging import get_logger

log = get_logger("vlm_client")


@dataclass
class VLMResult:
    """Result of a VLM localization call."""

    x: int  # Absolute pixel coordinate (post-DPI normalization)
    y: int
    confidence: float  # 0.0–1.0
    raw_response: str
    reasoning: str | None


class VLMClient(Protocol):
    """Protocol for VLM grounding clients."""

    async def localize(
        self,
        screenshot_png: bytes,
        task: str,
        display: DisplayMetadata,
    ) -> VLMResult: ...

    async def is_done_check(
        self,
        screenshot_png: bytes,
        indicator: str,
    ) -> bool: ...


class Holo2Client:
    """VLM client for Holo2-4B via vLLM (OpenAI-compatible endpoint)."""

    def __init__(self, endpoint: str = "http://localhost:8000/v1", model: str = "Hcompany/Holo2-4B") -> None:
        self._client = AsyncOpenAI(base_url=endpoint, api_key="not-needed")
        self._model = model

    async def localize(
        self,
        screenshot_png: bytes,
        task: str,
        display: DisplayMetadata,
    ) -> VLMResult:
        img_b64 = base64.b64encode(screenshot_png).decode("ascii")

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                        {
                            "type": "text",
                            "text": (
                                f"Task: {task}\n\n"
                                "Locate the UI element described in the task. "
                                "Return your response in this format:\n"
                                "<think>your reasoning</think>\n"
                                "<click>x, y</click>\n"
                                "<confidence>0.0-1.0</confidence>\n\n"
                                "Coordinates are normalized 0-1000 for both axes."
                            ),
                        },
                    ],
                }
            ],
            max_tokens=512,
            temperature=0.1,
        )

        raw = response.choices[0].message.content or ""
        log.debug("holo2_raw_response", response=raw[:200])

        parsed = parse_holo2_output(raw)
        x, y = normalize_coordinates(
            parsed.norm_x, parsed.norm_y, display.resolution[0], display.resolution[1]
        )

        return VLMResult(
            x=x,
            y=y,
            confidence=parsed.confidence,
            raw_response=raw,
            reasoning=parsed.reasoning,
        )

    async def is_done_check(self, screenshot_png: bytes, indicator: str) -> bool:
        img_b64 = base64.b64encode(screenshot_png).decode("ascii")

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                        {
                            "type": "text",
                            "text": (
                                f"Check if this condition is satisfied: {indicator}\n"
                                "Answer with exactly 'YES' or 'NO'."
                            ),
                        },
                    ],
                }
            ],
            max_tokens=10,
            temperature=0.0,
        )

        raw = (response.choices[0].message.content or "").strip().upper()
        return raw.startswith("YES")


class GroundNextClient:
    """VLM client for GroundNext-3B via vLLM (OpenAI-compatible endpoint)."""

    def __init__(self, endpoint: str = "http://localhost:8000/v1", model: str = "ServiceNow/GroundNext-3B") -> None:
        self._client = AsyncOpenAI(base_url=endpoint, api_key="not-needed")
        self._model = model

    async def localize(
        self,
        screenshot_png: bytes,
        task: str,
        display: DisplayMetadata,
    ) -> VLMResult:
        img_b64 = base64.b64encode(screenshot_png).decode("ascii")

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                        {
                            "type": "text",
                            "text": (
                                f"Locate the following UI element: {task}\n"
                                "Return the coordinates as normalized 0-1000 values "
                                "in JSON format: "
                                '{"x": <int>, "y": <int>, "confidence": <float>}'
                            ),
                        },
                    ],
                }
            ],
            max_tokens=256,
            temperature=0.1,
        )

        raw = response.choices[0].message.content or ""
        log.debug("groundnext_raw_response", response=raw[:200])

        parsed = parse_groundnext_output(raw)
        x, y = normalize_coordinates(
            parsed.norm_x, parsed.norm_y, display.resolution[0], display.resolution[1]
        )

        return VLMResult(
            x=x,
            y=y,
            confidence=parsed.confidence,
            raw_response=raw,
            reasoning=parsed.reasoning,
        )

    async def is_done_check(self, screenshot_png: bytes, indicator: str) -> bool:
        img_b64 = base64.b64encode(screenshot_png).decode("ascii")

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                        {
                            "type": "text",
                            "text": (
                                f"Is this condition satisfied: {indicator}\n"
                                "Answer with exactly 'YES' or 'NO'."
                            ),
                        },
                    ],
                }
            ],
            max_tokens=10,
            temperature=0.0,
        )

        raw = (response.choices[0].message.content or "").strip().upper()
        return raw.startswith("YES")


class MockVLMClient:
    """Mock VLM client for testing without a live model."""

    def __init__(
        self,
        default_x: int = 500,
        default_y: int = 500,
        default_confidence: float = 0.9,
    ) -> None:
        self._x = default_x
        self._y = default_y
        self._confidence = default_confidence
        self.call_count = 0

    async def localize(
        self,
        screenshot_png: bytes,
        task: str,
        display: DisplayMetadata,
    ) -> VLMResult:
        self.call_count += 1
        # Map normalized center to pixel coordinates
        x = int((self._x / 1000.0) * display.resolution[0])
        y = int((self._y / 1000.0) * display.resolution[1])
        return VLMResult(
            x=x,
            y=y,
            confidence=self._confidence,
            raw_response=f"mock: ({self._x}, {self._y})",
            reasoning="Mock VLM response",
        )

    async def is_done_check(self, screenshot_png: bytes, indicator: str) -> bool:
        return True
