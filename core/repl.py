"""Execute analysis code with the host user's permissions.

Each run starts with fresh variables, persistent helper bindings and
the caller's current analysis data. Plot and video capture are scoped
to the run. The tool uses the shared python_repl instance.
"""

import ast
import base64
import contextlib
import ctypes
import importlib
import json
import logging
import os
import re
import signal
import sys
import threading
import time
import traceback
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from io import StringIO
from pathlib import Path

import matplotlib
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from core.experiment_data import VIDEO_SUFFIXES

logger = logging.getLogger(__name__)


# The engine whose cell is running, so that helpers called by the cell can ask it where plots went.
_running_repl: ContextVar["CustomPythonREPL | None"] = ContextVar("behaveagent_running_repl", default=None)


def actual_plot_paths(paths):
    """Replace the plot names a running cell asked for by the files that were written."""
    engine = _running_repl.get()
    if engine is None or not engine._redirected_plot_paths:
        return paths
    return engine._rewrite_redirected_plot_paths(paths)


class ReplExecutionTimedOut(TimeoutError):
    """Raised when a bounded Discovery analysis exceeds its worker deadline."""


class _ReplInterrupt(BaseException):
    """Stops generated code from outside. Not an ``Exception``, so analysis code cannot swallow it."""


_FENCED_CODE = re.compile(r"\A\s*```(?:python|py)?[ \t]*\n(.*?)\n?```\s*\Z", re.DOTALL | re.IGNORECASE)
_REDACTED_QUERY = re.compile(r"\A\s*\[python_repl_tool query omitted from ")
_PLAIN_WORDS = re.compile(r"\A[A-Za-z][A-Za-z0-9_]*(?:[ ,;&/+-]+[A-Za-z0-9_'.]+){2,}[.!?]?\Z")

NOT_PYTHON_PREFIX = "This is not Python source code"


def _unfenced(code: str) -> str:
    """Drop a Markdown fence around the whole cell; some models add one."""
    match = _FENCED_CODE.match(code) if isinstance(code, str) else None
    return match.group(1) if match else code


def _not_python_reason(code: str) -> str | None:
    """Explain input that was never meant as code, where a syntax hint would mislead."""
    if _REDACTED_QUERY.match(code):
        return (
            f"{NOT_PYTHON_PREFIX}: it is the placeholder that replaces an earlier call in the conversation. "
            "Write the code for this step. The earlier code is in the python_repl log named in that result."
        )
    if _PLAIN_WORDS.match(code.strip()):
        return (
            f"{NOT_PYTHON_PREFIX}: `query` contains a description in words. Send the Python statements "
            "themselves, for example `print(list_experiment_files())` or `print(list_data())`."
        )
    return None


def _pandas():
    import pandas

    return pandas


# Names of the persistent helper bindings, grouped by origin. The union of the
# first three sets is the single source of truth for "core" (non-runtime)
# bindings; runtime bindings (analysis_data and friends) are injected per run.
BASE_REPL_NAMES = {
    "np",
    "pd",
    "plt",
    "os",
    "json",
    "datetime",
    "base64",
    "traceback",
    "logging",
    "logger",
    "format_array",
    "sns",
    "has_seaborn",
    "save_plot_to_experiment",
    "save_video_to_experiment",
    "get_experiment_videos_dir",
}

SDK_REPL_HELPER_NAMES = {
    "analysis_sdk",
    "artifact_registry",
    "publish_result",
    "remember_result",
    "list_published_results",
    "get_published_result",
    "list_data",
    "list_artifacts",
    "resolve_artifact",
    "describe_array",
    "load_artifact",
    "list_experiment_files",
    "load_experiment_file_text",
    "list_tracking_datasets",
    "list_tracking_models",
    "select_tracking_datasets",
    "load_tracking_dataset",
    "resolve_tracking_label",
    "accept_tracking_dataset",
    "list_accepted_tracking_datasets",
    "get_accepted_tracking_dataset",
    "apply_filters_to_tracking_dataset",
    "save_filtered_tracking_dataset",
    "register_derived_artifact",
    "list_derived_artifacts",
    "get_derived_artifact",
    "find_compatible_derived_artifact",
    "accept_geometry",
    "publish_geometry",
    "list_accepted_geometries",
    "get_accepted_geometry",
    "get_experiment_design",
    "update_experiment_design",
    "list_segmentation_masks",
    "load_segmentation_masks",
    "load_segmentation_mask_frame",
    "load_pointing_mask",
    "list_pointing_runs",
    "load_pointing_run",
    "load_pointing_points_for_video",
    "list_pointing_points",
    "pointing_points_by_label",
    "get_pointing_point",
    "get_pointing_line",
    "resolve_video_path",
    "safe_imread",
    "safe_imshow",
    "load_video_frame",
    "compute_silhouette_features",
    "find_methods",
    "load_method",
    "load_saved_code",
    "validate_method",
    "publish_method",
    "keypoints_on_frame",
    "trajectory_on_frame",
    "occupancy_heatmap_on_frame",
    "group_strip_plot",
    "effect_ci_plot",
    "mask_to_polygon",
    "mask_to_bbox",
}

REPL_CONTROL_NAMES = {"get_variables", "help_repl"}

REPL_RUNTIME_BINDING_NAMES = {
    "analysis_data",
    "segmentation_mask_data",
    "segmentation_masks_path",
    "segmentation_areas_path",
    "segmentation_centroids_path",
    "segmentation_bboxes_path",
    "pointing_points",
    "pointing_masks",
}

DANGEROUS_IMPORTS = {
    "subprocess",
    "socket",
    "requests",
    "httpx",
    "urllib",
    "dill",
    "cloudpickle",
    "importlib",
    "ctypes",
    "pty",
}
# Pure-computation submodules of otherwise-blocked packages.
ALLOWED_IMPORT_EXCEPTIONS = {"importlib.metadata", "urllib.parse"}
DANGEROUS_CALLS = {"exec", "eval", "compile", "__import__"}

# Shell/process/dynamic-import escape hatches reached through a still-importable
# module (e.g. the pre-bound ``os``). Blocking the module.attr call form closes
# the obvious `os.system(...)` / `subprocess.run(...)` holes. This raises the bar
# for the REPL; it is not a full sandbox (aliasing/getattr can still evade it).
DANGEROUS_ATTR_MODULES = {"os", "posix", "subprocess", "sys", "pty", "commands", "popen2"}
DANGEROUS_ATTR_CALLS = {
    "system",
    "popen",
    "startfile",
    "fork",
    "forkpty",
    "execl",
    "execle",
    "execlp",
    "execlpe",
    "execv",
    "execve",
    "execvp",
    "execvpe",
    "spawnl",
    "spawnle",
    "spawnlp",
    "spawnlpe",
    "spawnv",
    "spawnve",
    "spawnvp",
    "spawnvpe",
    "posix_spawn",
    "posix_spawnp",
    "Popen",
    "call",
    "run",
    "check_call",
    "check_output",
    "getoutput",
    "getstatusoutput",
}


@dataclass
class ReplRunResult:
    stdout: str = ""
    plot_paths: list[str] = field(default_factory=list)
    error: str | None = None


class CustomPythonREPL:
    def __init__(self):
        self.globals: dict = {}
        self.locals: dict = {}
        self._saved_figure_ids: set[int] = set()
        self._current_plot_paths: list[str] = []
        self._redirected_plot_paths: dict[str, str] = {}
        self._core_binding_names = set(BASE_REPL_NAMES | SDK_REPL_HELPER_NAMES | REPL_CONTROL_NAMES)
        self._install_static_environment()
        self._refresh_core_bindings()

    # Binding management

    def _refresh_core_bindings(self) -> None:
        """Snapshot the current helper bindings as the protected core set.

        Callers inject runtime bindings (analysis_data, mask paths, ...) into
        ``self.globals`` and call this so those helpers survive a ``reset()``.
        """
        self._core_bindings = {
            key: self.globals[key] for key in self._core_binding_names if key in self.globals
        }

    def _build_namespace(self) -> dict:
        """Return a fresh execution namespace seeded from the helper registry.

        The returned dict is the throwaway target for ``exec``; user-defined
        names land here and are discarded when the call ends, so nothing leaks
        between runs.
        """
        return dict(self.globals)

    def _rewrite_redirected_plot_paths(self, paths):
        def rewrite(path):
            if isinstance(path, dict):
                return {key: rewrite(value) for key, value in path.items()}
            if isinstance(path, list):
                return [rewrite(value) for value in path]
            if isinstance(path, tuple):
                return tuple(rewrite(value) for value in path)
            if not isinstance(path, (str, os.PathLike)):
                return path
            return self._redirected_plot_paths.get(os.fspath(path), path)

        return rewrite(paths)

    # Validation

    def _validate_code(self, code: str) -> ast.Module:
        if not isinstance(code, str) or not code.strip():
            raise ValueError("No Python code was provided to python_repl_tool.")
        try:
            tree = ast.parse(code, mode="exec")
            compile(tree, "<python_repl_tool>", "exec")
        except SyntaxError as exc:
            reason = _not_python_reason(code)
            if reason:
                raise ValueError(reason) from exc
            raise ValueError(f"Syntax error before execution: {exc}") from exc

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                dotted_names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                dotted_names = [node.module or ""]
            else:
                dotted_names = []
            for dotted_name in dotted_names:
                if dotted_name in ALLOWED_IMPORT_EXCEPTIONS:
                    continue
                if dotted_name.split(".")[0] in DANGEROUS_IMPORTS:
                    package = dotted_name.split(".")[0]
                    advice = (
                        " Import packages by name (`import cv2`). To run code saved earlier in this experiment, "
                        "use `load_saved_code(path_or_artifact_id)`."
                        if package == "importlib"
                        else ""
                    )
                    raise ValueError(f"Import '{package}' is not allowed in python_repl_tool.{advice}")

            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "__import__":
                    raise ValueError(
                        "Call to '__import__' is not allowed in python_repl_tool. "
                        "Use a normal top-level `import name` statement instead "
                        "(e.g. `import cv2`); dynamic __import__()/importlib is blocked. "
                        "Do not probe module availability with __import__ — just import what you need."
                    )
                if node.func.id in DANGEROUS_CALLS:
                    raise ValueError(
                        f"Call to '{node.func.id}' is not allowed in python_repl_tool. To run code saved earlier "
                        "in this experiment, use `module = load_saved_code(path_or_artifact_id)` and call "
                        "`module.function_name(...)`. For a shared library method, use `load_method(id)`."
                    )

            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in DANGEROUS_ATTR_MODULES
                and node.func.attr in DANGEROUS_ATTR_CALLS
            ):
                raise ValueError(
                    f"Call to '{node.func.value.id}.{node.func.attr}' is not allowed in "
                    "python_repl_tool. Shell/process execution is blocked; do the work with "
                    "the analysis libraries and pre-bound helpers instead."
                )
        return tree

    # Experiment-relative paths

    def _analysis_data(self) -> dict:
        data = self.globals.get("analysis_data") or {}
        return data if isinstance(data, dict) else {}

    def _experiment_plots_dir(self) -> str:
        data = self._analysis_data()
        root = data.get("experiment_root")
        if root:
            target = os.path.join(root, "plots")
        elif data.get("experiment_id"):
            target = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "..",
                "conversation_histories",
                str(data["experiment_id"]),
                "plots",
            )
        else:
            target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tmp", "plots")
        target = os.path.abspath(os.path.expanduser(target))
        os.makedirs(target, exist_ok=True)
        return target

    def _experiment_videos_dir(self) -> str:
        # Generated videos always go to the experiment's own videos directory,
        # never to video_metadata["videos_folder"] — that is the user's raw
        # input location and a generated file there could shadow a recording.
        data = self._analysis_data()
        root = data.get("experiment_root")
        videos_dir = (
            os.path.join(str(root), "videos")
            if root
            else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "videos")
        )
        videos_dir = os.path.abspath(os.path.expanduser(videos_dir))
        os.makedirs(videos_dir, exist_ok=True)
        return videos_dir

    def _execution_cwd(self) -> str | None:
        root = self._analysis_data().get("experiment_root")
        if not root:
            return None
        path = os.path.abspath(os.path.expanduser(str(root)))
        os.makedirs(path, exist_ok=True)
        os.makedirs(os.path.join(path, "derived_artifacts"), exist_ok=True)
        return path

    # Static helper environment (built once)

    def _install_static_environment(self) -> None:
        matplotlib.use("Agg")
        self._apply_plot_rcparams()

        def format_array(arr, precision=2):
            if isinstance(arr, np.ndarray):
                if arr.ndim == 0:
                    return f"{float(arr):.{precision}f}"
                if arr.ndim == 1:
                    return f"[{', '.join(f'{x:.{precision}f}' for x in arr)}]"
                return f"Array of shape {arr.shape}"
            return str(arr)

        try:
            import seaborn as sns

            has_seaborn = True
        except ImportError:
            has_seaborn = False

            class _DummySeaborn:
                def __getattr__(self, _name):
                    return lambda *args, **kwargs: None

            sns = _DummySeaborn()

        def save_video_to_experiment(filename=None):
            videos_dir = self._experiment_videos_dir()
            if filename is None:
                filename = f"video_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.mp4"
            if not str(filename).lower().endswith(".mp4"):
                filename = f"{filename}.mp4"
            return os.path.join(videos_dir, os.path.basename(str(filename)))

        def save_plot_to_experiment(filename=None, figure=None):
            fig = figure if figure is not None else plt.gcf()
            if filename is None:
                filename = f"plot_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
            if not str(filename).endswith(".png"):
                filename = f"{filename}.png"
            plot_path = os.path.join(self._experiment_plots_dir(), filename)
            fig.savefig(
                plot_path,
                dpi=300,
                bbox_inches="tight",
                pad_inches=0.1,
                facecolor="white",
                edgecolor="none",
                backend="Agg",
            )
            self._current_plot_paths.append(plot_path)
            self._saved_figure_ids.add(id(fig))
            print(f"Plot saved to: {plot_path}")
            return plot_path

        if has_seaborn:
            with contextlib.suppress(Exception):
                sns.set_theme(style="whitegrid", font_scale=1.0)
                sns.set_palette("husl")

        self.globals.update(
            {
                "np": np,
                "pd": _pandas(),
                "plt": plt,
                "os": os,
                "json": json,
                "datetime": datetime,
                "base64": base64,
                "traceback": traceback,
                "logging": logging,
                "logger": logger,
                "format_array": format_array,
                "sns": sns,
                "has_seaborn": has_seaborn,
                "save_plot_to_experiment": save_plot_to_experiment,
                "save_video_to_experiment": save_video_to_experiment,
                "get_experiment_videos_dir": self._experiment_videos_dir,
            }
        )
        self._add_helper_functions()

    def _apply_plot_rcparams(self) -> None:
        plt.style.use("default")
        plt.rcParams.update(
            {
                "figure.figsize": (10, 6),
                "figure.dpi": 300,
                "axes.grid": True,
                "grid.alpha": 0.3,
                "savefig.dpi": 300,
                "savefig.bbox": "tight",
                "savefig.pad_inches": 0.1,
                "font.size": 12,
                "axes.labelsize": 12,
                "axes.titlesize": 14,
                "xtick.labelsize": 10,
                "ytick.labelsize": 10,
                "legend.fontsize": 10,
                "lines.linewidth": 2,
                "lines.markersize": 6,
                "axes.linewidth": 1.2,
                "grid.linewidth": 0.8,
                "figure.facecolor": "white",
                "axes.facecolor": "white",
            }
        )

    def _add_helper_functions(self) -> None:
        self.globals.update(
            {
                "get_variables": self.get_variables,
                "help_repl": lambda: print(
                    "Available functions: get_variables(), help_repl(), list_data(), "
                    "list_artifacts(), list_experiment_files(), load_experiment_file_text(), "
                    "get_accepted_tracking_dataset(), accept_tracking_dataset(), "
                    "select_tracking_datasets(), load_tracking_dataset(), resolve_tracking_label(), "
                    "load_pointing_mask(geometry_id), load_pointing_mask(label, video_path=...), "
                    "list_pointing_runs(), load_pointing_run(), load_pointing_points_for_video(), "
                    "list_pointing_points(), pointing_points_by_label(), "
                    "get_pointing_point(), get_pointing_line(), "
                    "load_segmentation_mask_frame(), resolve_video_path(), load_video_frame(), safe_imread(), "
                    "safe_imshow(), keypoints_on_frame(), trajectory_on_frame(), occupancy_heatmap_on_frame(), "
                    "group_strip_plot(), effect_ci_plot(), "
                    "mask_to_polygon(), mask_to_bbox(), describe_array(), "
                    "publish_result(), remember_result(), accept_geometry(), publish_geometry(), "
                    "list_accepted_geometries(), get_accepted_geometry(), "
                    "get_experiment_design(), update_experiment_design(), "
                    "list_accepted_tracking_datasets(), register_derived_artifact(), "
                    "list_derived_artifacts(), get_derived_artifact()\n"
                    "Workflow: list/inspect available data, confirm keys/shapes/dtypes/labels, then compute. "
                    "Use publish_result('Title', metrics=...), publish_result('Title', facts=...), or "
                    "publish_result('Title', data=small_summary). For coordinate filtering, use the pre-bound "
                    "apply_filters_to_tracking_dataset() and save_filtered_tracking_dataset(); the saver promotes "
                    "the filtered coordinates as accepted tracking. Use result.filtered_coords_3d or "
                    "result.filtered_coords_flat for filtered coordinates. For reusable non-primary outputs, "
                    "save the file and call register_derived_artifact('stable_id', paths=..., "
                    "depends_on=..., parameters=..., qa_status=...) or pass one manifest dictionary "
                    "containing an id, label, or title. "
                    "To ground a spatial or tracking-quality claim visually, draw it on a real frame with "
                    "keypoints_on_frame(video, points, out_path), trajectory_on_frame(video, xy, out_path), or "
                    "occupancy_heatmap_on_frame(video, xy, out_path) and register the saved figure as a derived artifact. "
                    "Save every published primary result also as a statistical figure: group_strip_plot(values_by_group, out_path) "
                    "for per-unit group comparisons, effect_ci_plot(effects, out_path) for effects with intervals.\n"
                    "Available data: analysis_data, artifact_registry"
                ),
            }
        )

    # Scoped plot/video capture

    @contextlib.contextmanager
    def _capture_plots(self):
        """Scope experiment-aware plotting and video I/O for one REPL run.

        Registered relative video inputs are resolved through the canonical
        experiment inventory. Generated plot/video outputs are redirected to
        experiment-owned folders. Originals are restored on exit so none of
        the interception leaks beyond the REPL execution window.
        """
        original_show = plt.show
        original_savefig = plt.savefig
        original_fig_savefig = matplotlib.figure.Figure.savefig
        try:
            import cv2 as cv2_module
        except Exception:
            cv2_module = sys.modules.get("cv2")
        try:
            import imageio as imageio_module
            import imageio.v2 as imageio_v2_module
        except Exception:
            imageio_module = sys.modules.get("imageio")
            imageio_v2_module = sys.modules.get("imageio.v2")
        original_videocapture = getattr(cv2_module, "VideoCapture", None) if cv2_module else None
        original_videowriter = getattr(cv2_module, "VideoWriter", None) if cv2_module else None
        original_imageio_get_reader = getattr(imageio_module, "get_reader", None) if imageio_module else None
        original_imageio_v2_get_reader = (
            getattr(imageio_v2_module, "get_reader", None) if imageio_v2_module else None
        )

        def _resolve_registered_video_input(source):
            if not isinstance(source, (str, os.PathLike)):
                return source
            text = os.fspath(source).strip()
            if not text or "://" in text:
                return source
            expanded = os.path.expanduser(text)
            if os.path.exists(expanded):
                return source
            if Path(text).suffix.lower() not in VIDEO_SUFFIXES:
                return source
            resolver = self.globals.get("resolve_video_path")
            if not callable(resolver):
                return source
            return resolver(text)

        def intercepted_videocapture(source, *args, **kwargs):
            return original_videocapture(_resolve_registered_video_input(source), *args, **kwargs)

        def intercepted_imageio_get_reader(uri, *args, **kwargs):
            return original_imageio_get_reader(_resolve_registered_video_input(uri), *args, **kwargs)

        def intercepted_imageio_v2_get_reader(uri, *args, **kwargs):
            return original_imageio_v2_get_reader(_resolve_registered_video_input(uri), *args, **kwargs)

        def _redirect_relative_plot(fname_str: str) -> str | None:
            path = Path(fname_str)
            if path.is_absolute() or fname_str.startswith("tmp/"):
                return None
            if "long_term_memory" in path.parts:
                return os.path.join(self._experiment_plots_dir(), os.path.basename(fname_str))
            if ".." in path.parts:
                return os.path.join(self._experiment_plots_dir(), os.path.basename(fname_str))
            experiment_root = self._execution_cwd()
            if experiment_root:
                requested_path = os.path.abspath(fname_str)
                try:
                    if os.path.commonpath([experiment_root, requested_path]) != experiment_root:
                        return os.path.join(self._experiment_plots_dir(), os.path.basename(fname_str))
                except ValueError:
                    return os.path.join(self._experiment_plots_dir(), os.path.basename(fname_str))
            if path.parent == Path("."):
                return os.path.join(self._experiment_plots_dir(), os.path.basename(fname_str))
            resolved = os.path.abspath(fname_str)
            os.makedirs(os.path.dirname(resolved), exist_ok=True)
            return resolved

        def _redirect_relative_video(fname_str: str) -> str | None:
            if os.path.isabs(fname_str) or fname_str.startswith("tmp/"):
                return None
            parts = Path(fname_str).parts
            if "long_term_memory" in parts or ".." in parts or len(parts) == 1:
                return save_video_to_experiment_path(fname_str)
            resolved = os.path.abspath(fname_str)
            os.makedirs(os.path.dirname(resolved), exist_ok=True)
            return resolved

        def _record_redirect(requested: str, redirected: str) -> None:
            self._current_plot_paths.append(redirected)
            self._redirected_plot_paths[requested] = redirected
            if not os.path.isabs(requested):
                self._redirected_plot_paths[os.path.abspath(requested)] = redirected

        def _record_unredirected(fname_str: str) -> None:
            actual = fname_str if os.path.isabs(fname_str) else os.path.abspath(fname_str)
            if os.path.exists(actual):
                self._current_plot_paths.append(actual)
                if not os.path.isabs(fname_str):
                    self._redirected_plot_paths[fname_str] = actual

        def safe_show(*_args, **_kwargs):
            figures = [plt.figure(i) for i in plt.get_fignums()]
            if not figures:
                return
            plots_dir = self._experiment_plots_dir()
            for fig in figures:
                if id(fig) in self._saved_figure_ids:
                    continue
                plot_path = os.path.join(plots_dir, f"plot_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png")
                original_fig_savefig(
                    fig,
                    plot_path,
                    dpi=300,
                    bbox_inches="tight",
                    pad_inches=0.1,
                    facecolor="white",
                    edgecolor="none",
                    backend="Agg",
                )
                self._current_plot_paths.append(plot_path)
                print(f"Plot saved to: {plot_path}")
                self._saved_figure_ids.add(id(fig))
            plt.close("all")

        def intercepted_savefig(fname, *args, **kwargs):
            with contextlib.suppress(Exception):
                self._saved_figure_ids.add(id(plt.gcf()))
            if not isinstance(fname, (str, os.PathLike)):
                return original_savefig(fname, *args, **kwargs)
            fname_str = os.fspath(fname) if fname else None
            redirected = _redirect_relative_plot(fname_str) if fname_str else None
            if redirected:
                result = original_savefig(redirected, *args, **kwargs)
                _record_redirect(fname_str, redirected)
                return result
            result = original_savefig(fname, *args, **kwargs)
            if fname_str:
                _record_unredirected(fname_str)
            return result

        def intercepted_fig_savefig(self_fig, fname, *args, **kwargs):
            with contextlib.suppress(Exception):
                self._saved_figure_ids.add(id(self_fig))
            # PdfPages and other matplotlib backends pass writer/file objects
            # through Figure.savefig. They are destinations, not filenames;
            # converting them to strings creates a stray file named after the
            # object and leaves the intended PDF empty.
            if not isinstance(fname, (str, os.PathLike)):
                return original_fig_savefig(self_fig, fname, *args, **kwargs)
            fname_str = os.fspath(fname) if fname else None
            redirected = _redirect_relative_plot(fname_str) if fname_str else None
            if redirected:
                result = original_fig_savefig(self_fig, redirected, *args, **kwargs)
                _record_redirect(fname_str, redirected)
                return result
            result = original_fig_savefig(self_fig, fname, *args, **kwargs)
            if fname_str:
                _record_unredirected(fname_str)
            return result

        def intercepted_videowriter(filename, *args, **kwargs):
            fname_str = str(filename) if filename else None
            target = _redirect_relative_video(fname_str) if fname_str else None
            if target:
                logger.info("Redirecting VideoWriter output from %s to %s", fname_str, target)
                self._redirected_plot_paths[fname_str] = target
                if not os.path.isabs(fname_str):
                    self._redirected_plot_paths[os.path.abspath(fname_str)] = target
                filename = target
            return original_videowriter(filename, *args, **kwargs)

        def save_video_to_experiment_path(fname_str: str) -> str:
            videos_dir = self._experiment_videos_dir()
            return os.path.join(videos_dir, os.path.basename(fname_str))

        plt.show = safe_show
        plt.savefig = intercepted_savefig
        matplotlib.figure.Figure.savefig = intercepted_fig_savefig
        if original_videocapture is not None:
            cv2_module.VideoCapture = intercepted_videocapture
        if original_videowriter is not None:
            cv2_module.VideoWriter = intercepted_videowriter
        if original_imageio_get_reader is not None:
            imageio_module.get_reader = intercepted_imageio_get_reader
        if original_imageio_v2_get_reader is not None:
            imageio_v2_module.get_reader = intercepted_imageio_v2_get_reader
        try:
            yield
        finally:
            # Self-contained calls must not leak open figures into the next run.
            plt.close("all")
            plt.show = original_show
            plt.savefig = original_savefig
            matplotlib.figure.Figure.savefig = original_fig_savefig
            if original_videocapture is not None:
                cv2_module.VideoCapture = original_videocapture
            if original_videowriter is not None:
                cv2_module.VideoWriter = original_videowriter
            if original_imageio_get_reader is not None:
                imageio_module.get_reader = original_imageio_get_reader
            if original_imageio_v2_get_reader is not None:
                imageio_v2_module.get_reader = original_imageio_v2_get_reader

    # Execution

    @contextlib.contextmanager
    def _bounded_execution(self):
        """Let Stop, cancellation or a Discovery deadline interrupt generated Python.

        A watcher thread raises an exception inside the running cell, so the code
        itself runs at full speed (line tracing made Python loops up to three
        times slower). Python delivers the exception between two instructions: a
        long call inside a native library finishes first. On the main thread,
        SIGALRM also interrupts blocking waits when a deadline expires.
        """
        runtime = self._analysis_data().get("_discovery_task_runtime")
        runtime = runtime if isinstance(runtime, dict) else {}
        deadline = float(runtime.get("deadline_monotonic") or 0.0)

        from core.cancellation import ExecutionCancelled, get_current_cancel_event

        cancel_event = get_current_cancel_event()
        if not deadline and cancel_event is None:
            yield
            return

        def stop_error() -> BaseException | None:
            if cancel_event is not None and cancel_event.is_set():
                return ExecutionCancelled(
                    "Discovery analysis task cancelled." if deadline else "Execution cancelled by user."
                )
            if deadline and time.monotonic() >= deadline:
                return ReplExecutionTimedOut("Discovery analysis task exceeded its wall-clock allowance.")
            return None

        thread_id = ctypes.c_ulong(threading.get_ident())
        set_async_exception = ctypes.pythonapi.PyThreadState_SetAsyncExc
        lock = threading.Lock()
        finished = threading.Event()
        running = True

        def watch() -> None:
            interval = 0.2
            while True:
                wait = interval
                if deadline and interval == 0.2:
                    wait = min(wait, max(0.01, deadline - time.monotonic()))
                if finished.wait(wait):
                    return
                if stop_error() is None:
                    continue
                with lock:
                    if not running:
                        return
                    set_async_exception(thread_id, ctypes.py_object(_ReplInterrupt))
                # Repeat in case the code caught it with a bare ``except:``.
                interval = 1.0

        def disarm() -> None:
            nonlocal running
            while True:
                try:
                    with lock:
                        running = False
                        set_async_exception(thread_id, None)
                    finished.set()
                    return
                except _ReplInterrupt:
                    continue

        use_signal = bool(
            deadline
            and threading.current_thread() is threading.main_thread()
            and hasattr(signal, "setitimer")
            and hasattr(signal, "SIGALRM")
        )
        previous_handler = previous_timer = None

        def alarm_handler(signum, frame):
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            raise _ReplInterrupt

        error = stop_error()
        if error is not None:
            raise error
        try:
            try:
                if use_signal:
                    previous_handler = signal.getsignal(signal.SIGALRM)
                    signal.signal(signal.SIGALRM, alarm_handler)
                    previous_timer = signal.setitimer(
                        signal.ITIMER_REAL, max(0.001, deadline - time.monotonic())
                    )
                threading.Thread(target=watch, name="behaveagent-repl-watch", daemon=True).start()
                yield
            finally:
                disarm()
                if use_signal:
                    signal.setitimer(signal.ITIMER_REAL, 0.0)
                    if previous_handler is not None:
                        signal.signal(signal.SIGALRM, previous_handler)
                    if previous_timer and previous_timer[0] > 0:
                        signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])
        except _ReplInterrupt:
            raise (stop_error() or ExecutionCancelled("Execution cancelled by user.")) from None

    def run_structured(self, code: str) -> ReplRunResult:
        code = _unfenced(code)
        try:
            self._validate_code(code)
        except Exception as exc:
            return ReplRunResult(error=f"Error executing code: {exc}\n{traceback.format_exc()}")
        # publish_method(function=...) takes the method's source from this call.
        self.current_code = code

        self._current_plot_paths = []
        self._redirected_plot_paths = {}
        self._saved_figure_ids = set()
        namespace = self._build_namespace()
        running = _running_repl.set(self)
        old_stdout = sys.stdout
        old_cwd = os.getcwd()
        capture = StringIO()
        execution_cwd = self._execution_cwd()
        import_path_added = False

        try:
            sys.stdout = capture
            if execution_cwd:
                os.chdir(execution_cwd)
                # A module the analysis writes into the experiment folder imports
                # the way a script's own modules do.
                if execution_cwd not in sys.path:
                    sys.path.insert(0, execution_cwd)
                    import_path_added = True
                importlib.invalidate_caches()
            if matplotlib.get_backend() != "Agg":
                matplotlib.use("Agg")
            # Plot/video cleanup may execute substantial library code. Keep it
            # outside the bounded region so an expired trace cannot repeatedly
            # interrupt context-manager cleanup after the user code has already
            # been stopped.
            with self._capture_plots():
                with self._bounded_execution():
                    exec(code, namespace, namespace)
            return ReplRunResult(
                stdout=capture.getvalue() + self._discovery_time_notice(),
                plot_paths=list(dict.fromkeys(self._current_plot_paths)),
            )
        except SystemExit as exc:
            # exit() ends this cell only. Left alone it would end the worker
            # thread and leave the interface waiting for a run that is gone.
            plots = list(dict.fromkeys(self._current_plot_paths))
            if exc.code in (None, 0):
                note = "\n[The cell stopped at exit(). Code after that line did not run.]\n"
                return ReplRunResult(stdout=capture.getvalue() + note, plot_paths=plots)
            return ReplRunResult(
                stdout=capture.getvalue(),
                plot_paths=plots,
                error=f"Error executing code: The cell stopped itself with exit: {exc.code}\n{traceback.format_exc()}",
            )
        except Exception as exc:
            error_msg = f"Error executing code: {exc}\n{traceback.format_exc()}"
            logger.error(error_msg)
            return ReplRunResult(
                stdout=capture.getvalue(),
                plot_paths=list(dict.fromkeys(self._current_plot_paths)),
                error=error_msg,
            )
        finally:
            _running_repl.reset(running)
            sys.stdout = old_stdout
            if import_path_added:
                try:
                    sys.path.remove(execution_cwd)
                except ValueError:
                    pass
            os.chdir(old_cwd)

    def _discovery_time_notice(self) -> str:
        """Tell a Discovery worker, inside its own tool output, to wrap up.

        A worker cut by its deadline loses unregistered results, so the last
        fifth of the allowance (at least two minutes) is announced in every
        Python result instead of arriving as a silent cancellation.
        """

        runtime = self._analysis_data().get("_discovery_task_runtime")
        if not isinstance(runtime, dict):
            return ""
        deadline = float(runtime.get("deadline_monotonic") or 0.0)
        allowance = float(runtime.get("timeout_s") or 0.0)
        if not deadline or allowance <= 0:
            return ""
        remaining = deadline - time.monotonic()
        if remaining <= 0 or remaining > max(0.2 * allowance, 120.0):
            return ""
        return (
            f"\n[Discovery time notice] About {max(1, int(remaining // 60))} min of this task's "
            "allowance remain. Do not start new computations: register the declared outputs "
            "now, then finish with your summary and the DISCOVERY_RESULT block.\n"
        )

    def run(self, code: str) -> str:
        result = self.run_structured(code)
        if result.error:
            raise Exception(result.error)
        return result.stdout

    def reset(self) -> None:
        runtime = {name: self.globals[name] for name in REPL_RUNTIME_BINDING_NAMES if name in self.globals}
        self.globals = {}
        self.locals.clear()
        self._install_static_environment()
        self.globals.update(self._core_bindings)
        self.globals.update(runtime)
        self._refresh_core_bindings()

    def get_variables(self) -> dict:
        return {k: v for k, v in self.globals.items() if not k.startswith("_")}


# Module-level singleton
python_repl = CustomPythonREPL()
