"""Resolve experiment files and shared resources.

    conversation_histories/<id>/
      autosave.json  metadata.json
      long_term_memory/
        artifacts.json
        coordinates/  masks/  pointing/  geometry/  paradigm/  inspection/
      plots/  videos/  data/
      logs/
        python_repl/  run_metrics/  traces/<run_id>/

Experiments reference shared tracking models, skills and operational
definitions by ID. Their libraries live outside the experiment tree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CONVERSATIONS_DIRNAME = "conversation_histories"
MEMORY_DIRNAME = "long_term_memory"
LEDGER_FILENAME = "artifacts.json"


def experiment_root(analysis_data: dict | None) -> Path:
    """Use the explicit root, then the experiment ID, then the scratch directory.

    Call has_experiment_root before writing durable data that needs a session.
    """
    data = analysis_data or {}
    root = data.get("experiment_root")
    if root:
        return Path(str(root)).expanduser().resolve()
    experiment_id = data.get("experiment_id")
    if experiment_id:
        return REPO_ROOT / CONVERSATIONS_DIRNAME / str(experiment_id)
    return REPO_ROOT / "tmp"


def has_experiment_root(analysis_data: dict | None) -> bool:
    """True when a real experiment root is set (not the scratch fallback)."""
    data = analysis_data or {}
    return bool(data.get("experiment_root") or data.get("experiment_id"))


def experiment_ltm_dir(analysis_data: dict | None) -> Path:
    """Return the experiment's ``long_term_memory`` directory.

    Prefers an explicit ``long_term_memory_dir``; otherwise derives it from the
    experiment root (``experiment_root`` or ``conversation_histories/<id>``).
    Raises ``ValueError`` when no experiment is active.
    """
    data = analysis_data or {}
    ltm = data.get("long_term_memory_dir")
    if ltm:
        return Path(str(ltm)).expanduser().resolve()
    if not has_experiment_root(data):
        raise ValueError("No active experiment long_term_memory folder is set.")
    return experiment_root(data) / MEMORY_DIRNAME


def _ensured(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def memory_dir(analysis_data: dict | None, *parts: str) -> Path:
    """``<experiment>/long_term_memory[/<parts>]`` — the durable data root."""
    return _ensured(experiment_root(analysis_data).joinpath(MEMORY_DIRNAME, *parts))


def coordinates_dir(analysis_data: dict | None) -> Path:
    return memory_dir(analysis_data, "coordinates")


def masks_dir(analysis_data: dict | None) -> Path:
    return memory_dir(analysis_data, "masks")


def pointing_dir(analysis_data: dict | None) -> Path:
    return memory_dir(analysis_data, "pointing")


def geometry_dir(analysis_data: dict | None) -> Path:
    return memory_dir(analysis_data, "geometry")


def experiment_design_dir(analysis_data: dict | None) -> Path:
    return memory_dir(analysis_data, "experiment_design")


def derived_dir(analysis_data: dict | None) -> Path:
    return memory_dir(analysis_data, "derived")


def paradigm_dir(analysis_data: dict | None) -> Path:
    return memory_dir(analysis_data, "paradigm")


def inspection_dir(analysis_data: dict | None, *parts: str) -> Path:
    return memory_dir(analysis_data, "inspection", *parts)


def ledger_path(analysis_data: dict | None) -> Path:
    """``<experiment>/long_term_memory/artifacts.json`` — the artifact ledger."""
    return memory_dir(analysis_data) / LEDGER_FILENAME


def plots_dir(analysis_data: dict | None) -> Path:
    return _ensured(experiment_root(analysis_data) / "plots")


def videos_dir(analysis_data: dict | None) -> Path:
    return _ensured(experiment_root(analysis_data) / "videos")


def data_dir(analysis_data: dict | None) -> Path:
    return _ensured(experiment_root(analysis_data) / "data")


def logs_dir(analysis_data: dict | None, *parts: str) -> Path:
    return _ensured(experiment_root(analysis_data).joinpath("logs", *parts))


def repl_log_dir(analysis_data: dict | None) -> Path:
    return logs_dir(analysis_data, "python_repl")


def run_metrics_dir(analysis_data: dict | None) -> Path:
    return logs_dir(analysis_data, "run_metrics")


def traces_dir(analysis_data: dict | None, run_id: str | None = None) -> Path:
    return logs_dir(analysis_data, "traces", str(run_id)) if run_id else logs_dir(analysis_data, "traces")


def global_model_library_dir(analysis_data: dict | None = None) -> Path:
    """Resolve the shared model library. Lives outside any experiment root."""
    from tools.interactive.tracking_model_library import resolve_model_library_dir

    return resolve_model_library_dir(analysis_data)


def global_skills_dir(analysis_data: dict | None = None) -> Path:
    """Resolve the shared skills library. Lives outside any experiment root."""
    from core.skill_library import resolve_skills_dir

    skills_dir = None
    settings = (analysis_data or {}).get("skills_settings")
    if isinstance(settings, dict):
        skills_dir = settings.get("paths/skills") or settings.get("paths_skills")
    return resolve_skills_dir(skills_dir)


def global_operational_definition_library_dir(analysis_data: dict | None = None) -> Path:
    """Resolve the shared operational definition library outside experiments."""
    from core.operational_definitions import resolve_library_dir

    return resolve_library_dir(analysis_data)


def ensure_experiment_structure(root: Path | str) -> Path:
    """Create the standard per-experiment folder skeleton."""
    exp_path = Path(root).expanduser().resolve()
    for sub in ("videos", "data", MEMORY_DIRNAME, "plots"):
        (exp_path / sub).mkdir(parents=True, exist_ok=True)
    return exp_path


def relocate_paths(
    value: Any,
    source_root: Path,
    snapshot_root: Path,
    *,
    directories: tuple[str, ...] | None = None,
) -> Any:
    """Copy JSON metadata and rebase absolute paths inside the copied tree.

    A model snapshot includes its entire bundle. A Discovery fork shares only
    selected input directories, so references outside them keep their origin.
    """

    def relocate(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: relocate(child) for key, child in item.items()}
        if isinstance(item, list):
            return [relocate(child) for child in item]
        if not isinstance(item, str) or not item:
            return item
        try:
            candidate = Path(item).expanduser()
            if not candidate.is_absolute():
                return item
            relative = candidate.resolve().relative_to(source_root)
        except (OSError, RuntimeError, ValueError):
            return item
        if directories is not None and (not relative.parts or relative.parts[0] not in directories):
            return item
        return str(snapshot_root / relative)

    return relocate(value)


def is_durable_memory_path(path: Any) -> bool:
    """True when a path string points inside an experiment's durable memory."""
    text = str(path or "")
    return f"/{MEMORY_DIRNAME}/" in text or text.endswith(f"/{MEMORY_DIRNAME}")
