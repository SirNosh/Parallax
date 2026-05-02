"""Google Gen AI SDK wrapper for Gemini 3.1 Pro via Vertex AI."""

from __future__ import annotations

import asyncio
from functools import partial

from google import genai
from google.genai import types

from parallax.config import CloudConfig
from parallax.utils.logging import get_logger

log = get_logger("gemini_client")


class GeminiClient:
    """Thin wrapper around google.genai.Client for Vertex AI.

    Provides structured JSON output via response_json_schema.
    """

    def __init__(self, config: CloudConfig) -> None:
        self._config = config
        self._client = genai.Client(
            vertexai=True,
            project=config.project_id,
            location=config.location,
        )
        log.info(
            "gemini_client_initialized",
            project=config.project_id,
            location=config.location,
            model=config.model_id,
        )

    async def generate_json(
        self,
        system_prompt: str,
        user_content: list[types.Part],
        json_schema: dict,
    ) -> str:
        """Generate structured JSON output from Gemini.

        Args:
            system_prompt: System instruction for the model.
            user_content: List of content parts (text, images).
            json_schema: Pydantic-compatible JSON schema for response validation.

        Returns:
            Raw JSON string from the model.
        """
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=json_schema,
            temperature=self._config.temperature,
            max_output_tokens=self._config.max_output_tokens,
        )

        log.info("gemini_request", model=self._config.model_id, parts=len(user_content))

        # google-genai is sync; run in executor to avoid blocking the event loop
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            partial(
                self._client.models.generate_content,
                model=self._config.model_id,
                contents=user_content,
                config=config,
            ),
        )

        text = response.text
        log.info("gemini_response", length=len(text) if text else 0)
        return text  # type: ignore[return-value]

    async def generate_with_image(
        self,
        system_prompt: str,
        text_prompt: str,
        image_bytes: bytes,
        json_schema: dict,
        mime_type: str = "image/png",
    ) -> str:
        """Convenience method: text + single image → JSON."""
        parts = [
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            types.Part.from_text(text=text_prompt),
        ]
        return await self.generate_json(system_prompt, parts, json_schema)
