"""Launch the BehaveAgent interactive terminal."""

from __future__ import annotations

import argparse
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from behaveagent_cli.app import BehaveAgentCLI
from behaveagent_cli.commands import ParsedCommand
from core.runtime_settings import default_user_settings_path


def _log_to_file(folder: Path) -> None:
    """Keep warnings and tracebacks in ``cli.log`` beside the settings, not between the answers."""
    root = logging.getLogger()
    if root.handlers:
        return
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = RotatingFileHandler(
            folder / "cli.log", maxBytes=2_000_000, backupCount=1, encoding="utf-8", delay=True
        )
    except OSError:
        handler = logging.NullHandler()
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="behaveagent", description=__doc__)
    parser.add_argument("--experiment", help="experiment id to open or create")
    parser.add_argument("--experiments-dir", help="override the experiment root")
    parser.add_argument("--settings-path", help="override the user settings JSON")
    parser.add_argument("--model", help="main agent model for this session")
    parser.add_argument(
        "--runtime",
        choices=("direct", "codex"),
        help="main reasoning runtime for this session",
    )
    parser.add_argument(
        "--codex-model",
        help="Codex subscription model for this session (default: Codex default)",
    )
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument(
        "--no-auto-open-reviews",
        action="store_true",
        help="leave anchor reviews pending until `/review open`",
    )
    parser.add_argument(
        "--prompt",
        help="submit one prompt and keep the interactive terminal open",
    )
    parser.add_argument(
        "--prompt-once",
        metavar="TEXT",
        help="run one prompt, save the session and exit (0 done, 1 error, 2 needs a decision)",
    )
    parser.add_argument(
        "--add",
        action="append",
        metavar="PATH",
        help="copy a video or data file into the experiment first; repeat for several files",
    )
    parser.add_argument(
        "--discovery-once",
        nargs="?",
        const="",
        metavar="GOAL",
        help=(
            "run one Discovery job and exit; when GOAL is omitted, use the "
            "prepared experiment's saved Discovery goal"
        ),
    )
    parser.add_argument(
        "--discovery-profile",
        choices=("medium", "high", "max", "ultimate"),
        help="one-run Discovery profile override for --discovery-once",
    )
    parser.add_argument(
        "--discovery-parallel",
        type=int,
        choices=range(1, 7),
        metavar="1..6",
        help="one-run Discovery concurrency override for --discovery-once",
    )
    parser.add_argument(
        "--discovery-resume",
        metavar="RUN_DIR",
        help="resume one durable Discovery run directory in one-shot mode",
    )
    parser.add_argument(
        "--discovery-validation",
        choices=("exploratory", "strict"),
        help="completion policy for a new Discovery run; resumes retain the saved policy",
    )
    memory_group = parser.add_mutually_exclusive_group()
    memory_group.add_argument(
        "--discovery-dataset-memory",
        action="store_true",
        help="inherit prior-run directions, definitions, findings, and model accounts",
    )
    memory_group.add_argument(
        "--discovery-fresh",
        action="store_true",
        help="start without prior-run memory; same-data findings remain exploratory",
    )
    args = parser.parse_args(argv)
    if sum(value is not None for value in (args.prompt, args.prompt_once, args.discovery_once)) > 1:
        parser.error("--prompt, --prompt-once and --discovery-once are mutually exclusive")
    if args.discovery_once is None and (
        args.discovery_profile is not None
        or args.discovery_parallel is not None
        or args.discovery_validation is not None
        or args.discovery_resume is not None
        or args.discovery_dataset_memory
        or args.discovery_fresh
    ):
        parser.error("Discovery run overrides require --discovery-once")

    app = BehaveAgentCLI(
        experiment_id=args.experiment,
        experiments_dir=args.experiments_dir,
        settings_path=args.settings_path,
        model=args.model,
        runtime=args.runtime,
        codex_model=args.codex_model,
        no_color=args.no_color,
        auto_open_reviews=False if args.no_auto_open_reviews else None,
    )
    _log_to_file(Path(args.settings_path or default_user_settings_path()).expanduser().parent)
    if args.prompt_once is not None:
        return app.run_prompt_once(args.prompt_once, args.add)
    for path in args.add or []:
        app.execute_command(ParsedCommand("add", (path,), f"/add {path}"))
    if args.discovery_once is not None:
        return app.run_discovery_once(
            args.discovery_once,
            profile=args.discovery_profile or "",
            parallel_analyses=args.discovery_parallel,
            dataset_memory=(
                True if args.discovery_dataset_memory else (False if args.discovery_fresh else None)
            ),
            resume_run_dir=args.discovery_resume or "",
            **({"validation_mode": args.discovery_validation} if args.discovery_validation else {}),
        )
    if args.prompt:
        app.submit_prompt(args.prompt)
    return app.run_interactive()


if __name__ == "__main__":
    raise SystemExit(main())
