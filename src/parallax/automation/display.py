"""DPI-aware resolution, scale, and multi-monitor detection via ctypes."""

from __future__ import annotations

import sys

from parallax.schemas import DisplayMetadata


def get_display_metadata() -> DisplayMetadata:
    """Query the OS for physical display properties.

    Returns resolution in physical pixels, DPI scale factor,
    and number of monitors.
    """
    if sys.platform != "win32":
        # Fallback for non-Windows (e.g., testing on Linux/macOS)
        return DisplayMetadata(resolution=(1920, 1080), dpi_scale=1.0, monitors=1)

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    shcore = ctypes.windll.shcore  # type: ignore[attr-defined]

    # Physical pixel dimensions of the primary monitor
    width = user32.GetSystemMetrics(0)  # SM_CXSCREEN
    height = user32.GetSystemMetrics(1)  # SM_CYSCREEN

    # DPI scale from the primary monitor
    try:
        hdc = user32.GetDC(0)
        dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)  # type: ignore[attr-defined]  # LOGPIXELSX
        user32.ReleaseDC(0, hdc)
        dpi_scale = dpi / 96.0
    except (AttributeError, OSError):
        dpi_scale = 1.0

    # Monitor count
    monitor_count = user32.GetSystemMetrics(80)  # SM_CMONITORS

    return DisplayMetadata(
        resolution=(width, height),
        dpi_scale=dpi_scale,
        monitors=max(monitor_count, 1),
    )
