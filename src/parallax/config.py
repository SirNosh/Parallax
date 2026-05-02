"""Configuration loading: TOML file → Pydantic Settings."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, Field


class GeneralConfig(BaseModel):
    burst_size: int = 3
    max_bursts: int = 50
    max_full_recalculates: int = 3
    max_partial_per_step: int = 2
    log_level: str = "INFO"


class CloudConfig(BaseModel):
    project_id: str = ""
    location: str = "us-central1"
    model_id: str = "gemini-3.1-pro-preview"
    temperature: float = 0.2
    max_output_tokens: int = 8192
    timeout_seconds: int = 120


class EdgeConfig(BaseModel):
    vlm_backend: str = "holo2"
    vlm_endpoint: str = "http://localhost:8000/v1"
    confidence_threshold: float = 0.7
    screenshot_max_dimension: int = 1280


class AutomationConfig(BaseModel):
    wait_ready_interval_ms: int = 200
    wait_ready_timeout_ms: int = 10000
    post_action_wait_ms: int = 300
    pixel_delta_threshold: float = 0.01


class SafetyConfig(BaseModel):
    enable_blocklist: bool = True
    enable_confirmation: bool = True
    enable_rollback: bool = True
    max_clicks_per_second: int = 5
    forbidden_hotkeys: list[list[str]] = Field(
        default_factory=lambda: [["ctrl", "alt", "delete"], ["ctrl", "alt", "del"]]
    )


class WatchdogConfig(BaseModel):
    wait_poll_interval_s: int = 5
    wait_max_timeout_s: int = 120


class ParallaxConfig(BaseModel):
    """Root configuration model."""

    general: GeneralConfig = Field(default_factory=GeneralConfig)
    cloud: CloudConfig = Field(default_factory=CloudConfig)
    edge: EdgeConfig = Field(default_factory=EdgeConfig)
    automation: AutomationConfig = Field(default_factory=AutomationConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config.toml"


def load_config(path: Path | None = None) -> ParallaxConfig:
    """Load configuration from a TOML file, with env-var overrides."""
    config_path = path or _DEFAULT_CONFIG_PATH

    if config_path.exists():
        with open(config_path, "rb") as f:
            raw = tomllib.load(f)
    else:
        raw = {}

    cfg = ParallaxConfig(**raw)

    # Environment variable overrides
    if project_id := os.environ.get("GOOGLE_CLOUD_PROJECT"):
        cfg.cloud.project_id = project_id
    if vlm_endpoint := os.environ.get("PARALLAX_VLM_ENDPOINT"):
        cfg.edge.vlm_endpoint = vlm_endpoint
    if log_level := os.environ.get("PARALLAX_LOG_LEVEL"):
        cfg.general.log_level = log_level

    return cfg
