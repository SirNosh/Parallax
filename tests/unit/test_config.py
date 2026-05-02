"""Unit tests for configuration loading."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from parallax.config import ParallaxConfig, load_config


class TestConfigDefaults:
    def test_default_values(self):
        cfg = ParallaxConfig()
        assert cfg.general.burst_size == 3
        assert cfg.general.max_bursts == 50
        assert cfg.edge.confidence_threshold == 0.7
        assert cfg.safety.enable_blocklist is True
        assert cfg.automation.pixel_delta_threshold == 0.01

    def test_cloud_defaults(self):
        cfg = ParallaxConfig()
        assert cfg.cloud.model_id == "gemini-3.1-pro-preview"
        assert cfg.cloud.temperature == 0.2

    def test_watchdog_defaults(self):
        cfg = ParallaxConfig()
        assert cfg.watchdog.wait_poll_interval_s == 5
        assert cfg.watchdog.wait_max_timeout_s == 120


class TestConfigLoading:
    def test_load_from_toml(self, tmp_path):
        toml_content = b"""
[general]
burst_size = 5
log_level = "DEBUG"

[edge]
vlm_backend = "mock"
confidence_threshold = 0.8
"""
        config_file = tmp_path / "config.toml"
        config_file.write_bytes(toml_content)

        cfg = load_config(config_file)
        assert cfg.general.burst_size == 5
        assert cfg.general.log_level == "DEBUG"
        assert cfg.edge.vlm_backend == "mock"
        assert cfg.edge.confidence_threshold == 0.8

    def test_missing_file_uses_defaults(self, tmp_path):
        cfg = load_config(tmp_path / "nonexistent.toml")
        assert cfg.general.burst_size == 3

    def test_env_var_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")
        monkeypatch.setenv("PARALLAX_LOG_LEVEL", "DEBUG")

        cfg = load_config(tmp_path / "nonexistent.toml")
        assert cfg.cloud.project_id == "my-project"
        assert cfg.general.log_level == "DEBUG"

    def test_safety_forbidden_hotkeys(self):
        cfg = ParallaxConfig()
        assert ["ctrl", "alt", "delete"] in cfg.safety.forbidden_hotkeys
