"""Integration tests for Gemini client (requires live API access).

These tests are skipped by default. Run with:
    pytest tests/integration/test_gemini_client.py -m integration

Requires GOOGLE_CLOUD_PROJECT env var to be set.
"""

from __future__ import annotations

import os

import pytest

from parallax.cloud.gemini_client import GeminiClient
from parallax.config import CloudConfig

pytestmark = pytest.mark.skipif(
    not os.environ.get("GOOGLE_CLOUD_PROJECT"),
    reason="GOOGLE_CLOUD_PROJECT not set",
)


@pytest.fixture
def gemini_client():
    config = CloudConfig(project_id=os.environ["GOOGLE_CLOUD_PROJECT"])
    return GeminiClient(config)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_generate_json_basic(gemini_client):
    """Test basic JSON generation with Gemini."""
    from google.genai import types

    schema = {
        "type": "object",
        "properties": {
            "greeting": {"type": "string"},
        },
        "required": ["greeting"],
    }

    result = await gemini_client.generate_json(
        system_prompt="You are a helpful assistant.",
        user_content=[types.Part.from_text(text="Say hello in JSON format.")],
        json_schema=schema,
    )

    import json
    data = json.loads(result)
    assert "greeting" in data
