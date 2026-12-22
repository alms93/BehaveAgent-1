"""Prepare an isolated Discovery experiment from a completed landscape."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable

from core import state_store
from core.artifact_paths import relocate_paths
from core.discovery import (
    DiscoveryConfig,
    _write_json,
    start_discovery_from_landscape,
)
from core.experiments import ExperimentManager
from core.session_runtime import save_session

_BASE_CONTEXT_KEYS = {
    "accepted_geometries",
    "accepted_tracking_datasets",
    "data_files",
    "experiment_design",
    "experiment_design_metadata",
    "metrics_files",
    "pointing_masks",
    "pointing_points",
    "pointing_results",
}
_BASELINE_DIRECTORIES = (
    "data",
    "videos",
)


def _hardlink_tree(source: Path, target: Path) -> None:
    """Materialize an immutable tree without duplicating large inputs."""

    if not source.exists():
        return
    shutil.copytree(
        source,
        target,
        dirs_exist_ok=True,
        copy_function=os.link,
    )


def prepare_landscape_fork(
    *,
    experiments_dir: Path,
    source_experiment: str,
    source_run_dir: Path,
    target_experiment: str,
    excluded_definition_ids: Iterable[str],
) -> tuple[Path, dict[str, Any]]:
    manager = ExperimentManager(experiments_dir)
    source_root = manager.get_experiment_path(source_experiment).resolve()
    source_session_path = source_root / "autosave.json"
    if not source_session_path.is_file():
        raise ValueError(f"Source autosave does not exist: {source_session_path}")
    source_session = json.loads(source_session_path.read_text(encoding="utf-8"))
    source_analysis = source_session.get("analysis_data")
    if not isinstance(source_analysis, dict):
        raise ValueError("Source autosave has no analysis_data object.")
    source_context = state_store.flatten_context(source_analysis.get("analysis_context"))

    target_root = manager.create_experiment(
        target_experiment,
        target_experiment,
        "Isolated downstream Discovery rerun from a validated phenotype landscape.",
    ).resolve()
    for relative in _BASELINE_DIRECTORIES:
        _hardlink_tree(source_root / relative, target_root / relative)

    analysis_data = {
        key: value
        for key, value in source_analysis.items()
        if key
        not in {
            "analysis_context",
            "discovery",
            "discovery_budget",
            "discovery_budget_usage",
            "discovery_hypothesis_outcomes",
            "run_metrics",
            "pending_actions",
            "review_manifest_bindings",
            "visual_inspection_results",
        }
    }
    target_paths = manager.build_analysis_context(target_experiment)
    video_metadata = analysis_data.get("video_metadata")
    if isinstance(video_metadata, dict):
        target_paths["video_metadata"] = {**video_metadata, **target_paths["video_metadata"]}
    analysis_data.update(target_paths)
    analysis_data["analysis_context"] = {
        key: source_context[key] for key in _BASE_CONTEXT_KEYS if key in source_context
    }
    analysis_data["pending_actions"] = {}
    analysis_data["review_manifest_bindings"] = {}
    analysis_data["visual_inspection_results"] = []

    analysis_data = relocate_paths(analysis_data, source_root, target_root, directories=_BASELINE_DIRECTORIES)

    source_state = json.loads(
        (source_run_dir.expanduser().resolve() / "state.json").read_text(encoding="utf-8")
    )
    source_config = dict(source_state.get("config") or {})
    source_config["profile"] = "max"
    source_config["parallel_analyses"] = 5
    source_config["parallel_analyses_override"] = False
    source_config["dataset_memory"] = False
    config = DiscoveryConfig.from_dict(source_config)
    state = start_discovery_from_landscape(
        analysis_data,
        config,
        source_run_dir=source_run_dir,
        excluded_definition_ids=excluded_definition_ids,
    )

    save_session(
        target_root / "autosave.json",
        {"messages": [], "analysis_data": analysis_data},
    )
    settings_path = source_root / "discovery_settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
    settings.update(
        {
            "discovery/profile": "max",
            "discovery/parallel_analyses": 5,
            "discovery/dataset_memory": False,
            "discovery/trace_level": "errors",
        }
    )
    _write_json(target_root / "discovery_settings.json", settings)
    _write_json(
        target_root / "DISCOVERY_RUN_PLAN.json",
        {
            "goal": config.goal,
            "config": config.to_dict(),
            "run_id": state["run_id"],
            "run_dir": state["run_dir"],
            "landscape_import": state["landscape_import"],
            "launch": {
                "profile": "max",
                "parallel_workers": 5,
                "dataset_memory": False,
                "cuda_visible_devices": "0",
            },
        },
    )
    return target_root, state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, required=True)
    parser.add_argument("--source-experiment", required=True)
    parser.add_argument("--source-run-dir", type=Path, required=True)
    parser.add_argument("--target-experiment", required=True)
    parser.add_argument(
        "--exclude-definition",
        action="append",
        default=[],
        dest="excluded_definition_ids",
    )
    args = parser.parse_args()
    target_root, state = prepare_landscape_fork(
        experiments_dir=args.experiments_dir,
        source_experiment=args.source_experiment,
        source_run_dir=args.source_run_dir,
        target_experiment=args.target_experiment,
        excluded_definition_ids=args.excluded_definition_ids,
    )
    print(
        json.dumps(
            {
                "target_experiment": args.target_experiment,
                "target_root": str(target_root),
                "run_id": state["run_id"],
                "run_dir": state["run_dir"],
                "landscape_slots": state["landscape_import"]["analysis_slots_used"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
