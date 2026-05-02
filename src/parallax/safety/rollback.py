"""File snapshot and restore for rollback on ABORT or user rejection."""

from __future__ import annotations

import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from parallax.utils.logging import get_logger

log = get_logger("rollback")

_SNAPSHOT_BASE = Path(os.environ.get("LOCALAPPDATA", ".")) / "parallax" / "snapshots"


class RollbackManager:
    """Creates pre-action file snapshots and restores on demand."""

    def __init__(self, snapshot_base: Path | None = None) -> None:
        self.snapshot_base = snapshot_base or _SNAPSHOT_BASE
        self._current_session_dir: Path | None = None
        self._snapshots: dict[str, Path] = {}  # original_path -> snapshot_path

    @property
    def session_dir(self) -> Path:
        """Get or create the current session's snapshot directory."""
        if self._current_session_dir is None:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            self._current_session_dir = self.snapshot_base / ts
            self._current_session_dir.mkdir(parents=True, exist_ok=True)
            log.info("snapshot_session_created", path=str(self._current_session_dir))
        return self._current_session_dir

    def snapshot_file(self, file_path: str | Path) -> bool:
        """Create a backup copy of a file before modifying it.

        Returns:
            True if snapshot created, False if file doesn't exist.
        """
        src = Path(file_path)
        if not src.exists():
            log.debug("snapshot_skip_missing", path=str(src))
            return False

        # Flatten path for snapshot filename (replace separators)
        safe_name = str(src.resolve()).replace("\\", "_").replace("/", "_").replace(":", "")
        dest = self.session_dir / safe_name

        shutil.copy2(src, dest)
        self._snapshots[str(src.resolve())] = dest
        log.info("snapshot_created", original=str(src), snapshot=str(dest))
        return True

    def restore_file(self, file_path: str | Path) -> bool:
        """Restore a file from its snapshot.

        Returns:
            True if restored, False if no snapshot exists.
        """
        key = str(Path(file_path).resolve())
        snapshot = self._snapshots.get(key)
        if snapshot is None or not snapshot.exists():
            log.warning("restore_no_snapshot", path=key)
            return False

        shutil.copy2(snapshot, key)
        log.info("file_restored", path=key, from_snapshot=str(snapshot))
        return True

    def restore_all(self) -> int:
        """Restore all snapshotted files.

        Returns:
            Number of files restored.
        """
        count = 0
        for original, snapshot in self._snapshots.items():
            if snapshot.exists():
                shutil.copy2(snapshot, original)
                count += 1
                log.info("file_restored", path=original)
        return count

    def cleanup(self) -> None:
        """Remove the current session's snapshot directory."""
        if self._current_session_dir and self._current_session_dir.exists():
            shutil.rmtree(self._current_session_dir, ignore_errors=True)
            log.info("snapshots_cleaned", path=str(self._current_session_dir))
        self._snapshots.clear()
        self._current_session_dir = None
