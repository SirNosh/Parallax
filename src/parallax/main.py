"""CLI entry point for Parallax."""

from __future__ import annotations

import argparse
import asyncio
import sys

from parallax.automation.display import get_display_metadata
from parallax.cloud.gemini_client import GeminiClient
from parallax.config import load_config
from parallax.edge.vlm_client import GroundNextClient, Holo2Client, MockVLMClient
from parallax.state_machine import AgentStateMachine
from parallax.utils.logging import setup_logging, get_logger


def build_vlm_client(backend: str, endpoint: str):  # type: ignore[return]
    """Construct the appropriate VLM client."""
    if backend == "holo2":
        return Holo2Client(endpoint=endpoint)
    elif backend == "groundnext":
        return GroundNextClient(endpoint=endpoint)
    elif backend == "mock":
        return MockVLMClient()
    else:
        raise ValueError(f"Unknown VLM backend: {backend}")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        prog="parallax",
        description="Parallax: Edge-Cloud Hierarchical UI Agent",
    )
    parser.add_argument(
        "intent",
        nargs="?",
        help="The task to perform (e.g., 'Open Notepad and type Hello World')",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.toml",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last checkpoint",
    )
    parser.add_argument(
        "--vlm-backend",
        choices=["holo2", "groundnext", "mock"],
        default=None,
        help="Override VLM backend",
    )
    args = parser.parse_args()

    # Load configuration
    from pathlib import Path

    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)

    # Apply CLI overrides
    if args.vlm_backend:
        config.edge.vlm_backend = args.vlm_backend

    # Setup logging
    setup_logging(config.general.log_level)
    log = get_logger("main")

    # Display metadata
    display = get_display_metadata()
    print(f"[INIT] Display: {display.resolution[0]}x{display.resolution[1]} "
          f"@ {display.dpi_scale}x DPI, {display.monitors} monitor(s)")

    # Check for resume
    checkpoint = None
    if args.resume:
        checkpoint = AgentStateMachine.load_checkpoint()
        if checkpoint:
            print(f"[RESUME] Found checkpoint in state: {checkpoint.state}")
            if not args.intent:
                args.intent = checkpoint.macro_intent
        else:
            print("[RESUME] No checkpoint found.")

    # Get intent
    if not args.intent:
        try:
            args.intent = input("[INPUT] What would you like me to do? ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[EXIT] Cancelled.")
            sys.exit(0)

    if not args.intent:
        print("[ERROR] No intent provided.")
        sys.exit(1)

    print(f"[INTENT] {args.intent}")

    # Build components
    gemini = GeminiClient(config.cloud)
    vlm = build_vlm_client(config.edge.vlm_backend, config.edge.vlm_endpoint)

    # Create and run state machine
    machine = AgentStateMachine(
        config=config,
        gemini_client=gemini,
        vlm_client=vlm,
        display=display,
    )

    try:
        asyncio.run(machine.run(args.intent, resume=checkpoint))
    except KeyboardInterrupt:
        print("\n[INTERRUPT] Saving checkpoint and exiting...")
        log.info("interrupted_by_user")
    except Exception as e:
        log.error("fatal_error", error=str(e))
        print(f"\n[ERROR] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
