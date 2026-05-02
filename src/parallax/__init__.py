"""Parallax: Edge-Cloud Hierarchical UI Agent."""

from __future__ import annotations

import sys

# DPI-aware initialization — MUST run before any PIL/PyAutoGUI imports.
# Per-Monitor V2 awareness ensures screenshot capture at native resolution
# and GetSystemMetrics returns physical pixels.
if sys.platform == "win32":
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        # Fallback for older Windows versions
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            pass

__version__ = "0.1.0"
