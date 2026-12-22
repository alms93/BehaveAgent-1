"""UI-neutral experiment directory and metadata ownership.

The Qt application and terminal clients share this manager.  Keeping experiment
paths here prevents either front end from becoming the source of truth for
workspace layout or metadata persistence.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from core.file_store import atomic_write_json


def _validated_experiment_id(experiment_id: str) -> str:
    """Return a safe, single-directory experiment identifier."""
    value = str(experiment_id or "").strip()
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or Path(value).is_absolute()
    ):
        raise ValueError("experiment_id must be a non-empty directory name")
    return value


class ExperimentManager:
    """Manage experiment workspaces and their metadata.

    Methods are safe to call from the UI thread or an interactive terminal
    runner.  Metadata updates are serialized within the process and use atomic
    replacement so readers never observe a partially written JSON document.
    """

    def __init__(self, experiments_dir: str | os.PathLike[str] = "conversation_histories"):
        self.experiments_dir = Path(experiments_dir).expanduser().resolve()
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self._metadata_lock = threading.RLock()

    def get_experiment_path(self, experiment_id: str) -> Path:
        """Get the full path to an experiment directory."""
        return self.experiments_dir / _validated_experiment_id(experiment_id)

    def get_videos_path(self, experiment_id: str) -> Path:
        """Get the videos directory for an experiment."""
        return self.get_experiment_path(experiment_id) / "videos"

    def get_data_path(self, experiment_id: str) -> Path:
        """Get the data directory for an experiment."""
        return self.get_experiment_path(experiment_id) / "data"

    def get_long_term_memory_path(self, experiment_id: str) -> Path:
        """Get the long-term memory directory for an experiment."""
        return self.get_experiment_path(experiment_id) / "long_term_memory"

    def get_plots_path(self, experiment_id: str) -> Path:
        """Get the plots directory for an experiment."""
        return self.get_experiment_path(experiment_id) / "plots"

    def ensure_experiment_structure(self, experiment_id: str) -> Path:
        """Create the standard folder structure for an experiment if needed."""
        from core.artifact_paths import ensure_experiment_structure

        exp_path = self.get_experiment_path(experiment_id)
        exp_path.mkdir(parents=True, exist_ok=True)
        return ensure_experiment_structure(exp_path)

    def get_session_path(self, experiment_id: str, filename: str = "autosave.json") -> Path:
        """Get a session path within an experiment.

        Session filenames are constrained to a filename rather than a relative
        path so CLI input cannot escape the active experiment workspace.
        """
        name = str(filename or "").strip()
        if not name or name in {".", ".."} or "/" in name or "\\" in name or Path(name).name != name:
            raise ValueError("filename must be a non-empty file name")
        return self.get_experiment_path(experiment_id) / name

    def experiment_exists(self, experiment_id: str) -> bool:
        """Check if an experiment directory exists."""
        return self.get_experiment_path(experiment_id).is_dir()

    def create_experiment(self, experiment_id: str, name: str, description: str = "") -> Path:
        """Create a new experiment directory with metadata."""
        experiment_id = _validated_experiment_id(experiment_id)
        display_name = str(name or "").strip()
        if not display_name:
            raise ValueError("name must be non-empty")

        with self._metadata_lock:
            exp_path = self.get_experiment_path(experiment_id)
            if exp_path.exists():
                raise ValueError(f"Experiment {experiment_id} already exists")

            self.ensure_experiment_structure(experiment_id)
            now = datetime.now().isoformat()
            metadata = {
                "name": display_name,
                "description": str(description or ""),
                "created": now,
                "last_accessed": now,
                "version": "1.0",
            }
            atomic_write_json(exp_path / "metadata.json", metadata, default=str)
            return exp_path

    def list_experiments(self) -> list[dict[str, Any]]:
        """Return known experiments with metadata, newest access first."""
        with self._metadata_lock:
            if not self.experiments_dir.exists():
                return []

            experiments: list[dict[str, Any]] = []
            for item in self.experiments_dir.iterdir():
                if not item.is_dir():
                    continue
                metadata = self.get_experiment_metadata(item.name)
                if not metadata:
                    continue
                experiments.append(
                    {
                        "id": item.name,
                        "name": metadata.get("name", item.name),
                        "description": metadata.get("description", ""),
                        "created": metadata.get("created", ""),
                        "last_accessed": metadata.get("last_accessed", ""),
                        "path": item,
                    }
                )

            experiments.sort(key=lambda item: item.get("last_accessed", ""), reverse=True)
            return experiments

    def update_last_accessed(self, experiment_id: str) -> bool:
        """Atomically update the last-accessed timestamp.

        Return False for a missing or unreadable metadata document.
        """
        with self._metadata_lock:
            metadata_path = self.get_experiment_path(experiment_id) / "metadata.json"
            if not metadata_path.exists():
                return False
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if not isinstance(metadata, dict):
                    return False
                metadata["last_accessed"] = datetime.now().isoformat()
                atomic_write_json(metadata_path, metadata, default=str)
                return True
            except Exception:
                return False

    def get_experiment_metadata(self, experiment_id: str) -> dict[str, Any]:
        """Get experiment metadata, or an empty mapping if it is unreadable."""
        with self._metadata_lock:
            metadata_path = self.get_experiment_path(experiment_id) / "metadata.json"
            if not metadata_path.exists():
                return {}
            try:
                payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
            return payload if isinstance(payload, dict) else {}

    def build_analysis_context(self, experiment_id: str) -> dict[str, Any]:
        """Build the canonical runtime paths owned by an experiment."""
        experiment_id = _validated_experiment_id(experiment_id)
        root = self.ensure_experiment_structure(experiment_id).resolve()
        return {
            "experiment_id": experiment_id,
            "experiment_root": str(root),
            "working_directory": str(root),
            "data_dir": str(self.get_data_path(experiment_id).resolve()),
            "long_term_memory_dir": str(self.get_long_term_memory_path(experiment_id).resolve()),
            "plots_dir": str(self.get_plots_path(experiment_id).resolve()),
            "video_metadata": {"videos_folder": str(self.get_videos_path(experiment_id).resolve())},
        }


__all__ = ["ExperimentManager"]
