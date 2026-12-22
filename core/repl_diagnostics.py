"""Error diagnostics for python_repl_tool.

Maps common analysis-code failures to compact, machine-readable hints that steer
the agent toward the right loader helper instead of retrying blindly. These are
pure functions of the error text and the current analysis_data.

The catalogue of failures lives in an ordered rules table inside
``_classify_repl_error``: the first rule whose condition matches wins, and rules
fall back to a generic ``runtime_error`` hint.
"""

import ast
import json
import re
from typing import Any

from core import state_store

INTERNAL_REPL_MODULE_NAMES = {"analysis_sdk"}


def _installed_version(module_name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(str(module_name).split(".")[0])
    except Exception:
        return None


def _analysis_context_keys(analysis_data: dict) -> list[str]:
    context = state_store.read_memory(analysis_data)
    return sorted(str(k) for k in context.keys()) if isinstance(context, dict) else []


def _pointing_point_labels(analysis_data: dict) -> list[str]:
    context = state_store.read_memory(analysis_data)
    pointing_points = context.get("pointing_points") if isinstance(context, dict) else {}
    if not isinstance(pointing_points, dict):
        return []
    return sorted(str(label) for label in pointing_points.keys())


def _tracking_labels(analysis_data: dict) -> list[str]:
    context = state_store.read_memory(analysis_data)
    tracking = context.get("tracking_results") if isinstance(context, dict) else {}
    if not isinstance(tracking, dict):
        tracking = {}
    candidates: list[Any] = []
    latest = tracking.get("latest")
    if isinstance(latest, dict):
        candidates.extend(latest.get("labels") or [])
    candidates.extend(tracking.get("labels") or [])
    by_video = tracking.get("results_by_video")
    if isinstance(by_video, dict):
        for item in by_video.values():
            if isinstance(item, dict):
                candidates.extend(item.get("labels") or [])
    accepted = context.get("accepted_tracking_datasets") if isinstance(context, dict) else {}
    if isinstance(accepted, dict):
        for item in accepted.values():
            if isinstance(item, dict):
                candidates.extend(item.get("labels") or [])
    tracking_state = analysis_data.get("tracking_state")
    state_results = tracking_state.get("tracking_results") if isinstance(tracking_state, dict) else {}
    if isinstance(state_results, dict):
        for item in state_results.values():
            if isinstance(item, dict):
                candidates.extend(item.get("labels") or [])
    return sorted({str(label) for label in candidates if str(label or "").strip()})


def _label_match_key(label: Any) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else " " for char in str(label or "").strip())
    return "_".join(cleaned.split())


def _suggest_label_match(missing: str, available: list[str]) -> str | None:
    missing_key = _label_match_key(missing)
    if not missing_key:
        return None
    missing_parts = set(missing_key.split("_"))
    scored: list[tuple[int, str]] = []
    for label in available:
        label_key = _label_match_key(label)
        if not label_key:
            continue
        label_parts = set(label_key.split("_"))
        score = 0
        if label_key == missing_key:
            score = 100
        elif label_key.endswith(f"_{missing_key}") or label_key.startswith(f"{missing_key}_"):
            score = 90
        elif missing_parts and missing_parts.issubset(label_parts):
            score = 80
        elif missing_key in label_key:
            score = 70
        if score:
            scored.append((score, label))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None
    return scored[0][1]


def _missing_label_error(text: str) -> tuple[str, list[str]] | None:
    match = re.search(r"Missing required label\s+([^;\n]+);\s*labels=(\[[^\n]+\])", text)
    if not match:
        return None
    missing = match.group(1).strip().strip("'\"")
    try:
        labels = ast.literal_eval(match.group(2))
    except Exception:
        labels = []
    if not isinstance(labels, list):
        labels = []
    return missing, [str(label) for label in labels]


# Simple substring/regex rules: (predicate(text_lowered_and_raw) -> bool, summary dict).
# Order matters — the first match wins. Rules needing analysis_data or regex
# groups are handled separately in _classify_repl_error before this table.
_SIMPLE_ERROR_RULES: list[tuple[Any, dict]] = [
    (
        lambda t, low: bool(
            re.search(
                r"AttributeError: 'dict' object has no attribute '(?:astype|shape|dtype|ndim|size|reshape|flatten|ravel|squeeze|transpose|T)'",
                t,
            )
        ),
        {
            "type": "dictionary_used_as_array",
            "suggested_next_step": (
                "The failing value is a dictionary, not an array. Inspect its keys and select "
                "the numeric field before calling array methods; do not convert the whole dict "
                "with np.asarray(). For load_pointing_mask(...) and "
                "load_segmentation_mask_frame(...), use result['mask']; for "
                "load_video_frame(...), use result['frame']; for load_tracking_dataset(...), "
                "use result['coords_3d'] or result['coords_flat'] according to the required shape. "
                "Keep the original dictionary for metadata and provenance. For other dictionaries, "
                "inspect keys rather than assuming a field. Fix the field access where the value "
                "is loaded, including values passed into helper functions, and rerun only the failed stage."
            ),
        },
    ),
    (
        lambda t, low: "publish_result()" in t and "positional argument" in t,
        {
            "type": "publish_result_call_shape",
            "suggested_next_step": "Call publish_result(title, data) for a single data object, or use keyword fields such as publish_result('Title', metrics=metrics, facts=facts, artifacts=paths).",
        },
    ),
    (
        lambda t, low: "could not open video" in low or "couldn't open video" in low,
        {
            "type": "video_open_failed",
            "suggested_next_step": (
                "A bare video filename does not resolve for raw cv2.VideoCapture (it is relative to cwd, "
                "but videos live in the experiment `videos/` folder). Call `path = resolve_video_path(video)` "
                "and pass that absolute path to cv2.VideoCapture; or use load_video_frame(video, i) for frames."
            ),
        },
    ),
    (
        lambda t, low: "!_src.empty()" in t or "could not read image" in low,
        {
            "type": "empty_image",
            "suggested_next_step": (
                "Use safe_imread() or load_video_frame() and verify the path exists. "
                "Both helpers already return RGB arrays; do not convert or swap color channels."
            ),
        },
    ),
    (
        lambda t, low: "too many indices" in t,
        {
            "type": "array_shape_mismatch",
            "suggested_next_step": (
                "The code indexed a flat/2D array as if it were 3D. For tracking datasets, "
                "use `record = get_accepted_tracking_dataset(video)` then `ds = load_tracking_dataset(record)`; "
                "use coords_3d for per-label indexing shaped (frames, labels, 2). coords_flat is 2D."
            ),
        },
    ),
    (
        lambda t, low: "has no attribute 'shape'" in t,
        {
            "type": "wrong_object_type",
            "suggested_next_step": "A metadata dict was treated like an array. For video masks use load_segmentation_mask_frame(...); for static masks use load_pointing_mask(...); for tracking use load_tracking_dataset().",
        },
    ),
    (
        lambda t, low: "has no attribute 'coords_filtered'" in t,
        {
            "type": "coordinate_filter_result_attribute",
            "suggested_next_step": "CoordinateFilterResult exposes filtered coordinates as result.filtered_coords_3d and result.filtered_coords_flat, not result.coords_filtered.",
        },
    ),
    (
        lambda t, low: "Input z must be at least a (2, 2) shaped array" in t,
        {
            "type": "invalid_contour_input",
            "suggested_next_step": "A bbox/metadata row was passed to contour instead of a 2D mask. Use load_segmentation_mask_frame(frame_index, object_index)['mask'] or load_pointing_mask(label)['mask'].",
        },
    ),
    (
        lambda t, low: "list index out of range" in t,
        {
            "type": "empty_list_or_bad_index",
            "suggested_next_step": "Check list lengths before indexing; use list_data() to see what is available.",
        },
    ),
    (
        lambda t, low: "KeyError: 0" in t,
        {
            "type": "dict_indexed_like_list",
            "suggested_next_step": "A dictionary was indexed with 0. Inspect obj.keys() or use documented loader fields instead of positional indexing.",
        },
    ),
    (
        lambda t, low: "operands could not be broadcast together" in t,
        {
            "type": "array_shape_broadcast_mismatch",
            "suggested_next_step": "Inspect both array shapes before combining masks/images. Resize masks into one frame coordinate space with nearest-neighbor interpolation, or use loader helpers that report mask/frame dimensions.",
        },
    ),
    (
        lambda t, low: "has no attribute 'keys'" in t,
        {
            "type": "wrong_object_type",
            "suggested_next_step": "Print type(x) or use list_data()/list_artifacts() instead of assuming dict shape.",
        },
    ),
    (
        lambda t, low: "Image data of dtype object cannot be converted to float" in t,
        {
            "type": "invalid_image_array_dtype",
            "suggested_next_step": "Do not pass object/ragged arrays to imshow. Select a numeric image/mask field with load_video_frame(), load_pointing_mask(), load_segmentation_mask_frame(), or get point coordinates with get_pointing_point(label)['xy_px']; plot images/masks with safe_imshow().",
        },
    ),
]

_UNAVAILABLE_HELPER_HINTS = {
    "recall_result": (
        "`recall_result` is not available inside python_repl_tool. Use direct file paths "
        "from published results, or inspect `analysis_data['analysis_context']['python_repl_results']` "
        "for compact prior REPL records."
    ),
    "process_video_upload": (
        "`process_video_upload` is not available inside python_repl_tool. "
        "For tracking analyses, use `record = get_accepted_tracking_dataset(video)` and "
        "`ds = load_tracking_dataset(record)`; read `fps` from `ds['fps']`."
    ),
}


def _missing_key_summary(missing: str, analysis_data: dict) -> dict:
    pointing_labels = _pointing_point_labels(analysis_data)
    tracking_labels = _tracking_labels(analysis_data)
    tracking_suggestion = _suggest_label_match(missing, tracking_labels)
    if missing in {"x", "y", "X", "Y"}:
        return {
            "type": "pointing_coordinate_field",
            "missing_key": missing,
            "suggested_next_step": (
                "Pointing points store pixel coordinates as `x_px`/`y_px` (not `x`/`y`). "
                "In a saved pointing batch JSON read `frame['returned_points'][i]['x_px']` / `['y_px']`, "
                "or use `get_pointing_point(label)['xy_px']` for a single saved landmark."
            ),
        }
    if missing in {"coords", "coordinates"}:
        return {
            "type": "missing_tracking_coordinate_key",
            "missing_key": missing,
            "valid_tracking_dataset_keys": ["coordinate_key", "coords_flat", "coords_3d", "labels", "fps"],
            "suggested_next_step": (
                "Use `record = get_accepted_tracking_dataset(video)`, then "
                "`ds = load_tracking_dataset(record)`. The loaded tracking dataset exposes "
                "`coordinate_key`, `coords_flat`, `coords_3d`, `labels`, and `fps`; "
                "do not use `coords` or `coordinates`."
            ),
        }
    if tracking_suggestion:
        return {
            "type": "missing_tracking_label",
            "missing_label": missing,
            "available_labels": tracking_labels,
            "suggested_label": tracking_suggestion,
            "suggested_next_step": (
                f"Use `dataset['label_indices'][{json.dumps(missing)}]`; it safely resolves "
                f"to the unique stored label `{tracking_suggestion}`. Exact labels remain "
                "available, and ambiguous multi-animal suffixes intentionally raise."
            ),
        }
    if missing in pointing_labels:
        suggested = (
            f"`{missing}` is a static pointing landmark, not a mask/raw dict key. "
            f"Use `get_pointing_point({json.dumps(missing)})['xy_px']`, "
            "`pointing_points_by_label()`, or `list_pointing_points()`."
        )
    elif "corner" in missing.lower() or "arena" in missing.lower():
        suggested = (
            f"`{missing}` looks like a pointing landmark from a saved pointing_tool run. "
            "Use `list_pointing_runs()` and `load_pointing_points_for_video(video)` instead of parsing raw metadata; "
            "saved metadata may store coordinates as separate `x_px`/`y_px` fields rather than `xy_px`."
        )
    else:
        suggested = "Inspect list_data() and use loader helpers instead of direct nested-key access."
    return {
        "type": "missing_key",
        "missing_key": missing,
        "analysis_context_keys": _analysis_context_keys(analysis_data),
        "available_pointing_points": pointing_labels[:20],
        "suggested_next_step": suggested,
    }


def _classify_repl_error(error_text: str, analysis_data: dict) -> str:
    """Return a compact machine-readable hint block for common analysis-code errors."""
    text = str(error_text or "")
    low = text.lower()

    summary = _select_error_summary(text, low, analysis_data)
    return "REPL_ERROR_SUMMARY\n" + json.dumps(summary, indent=2, default=str)


def _select_error_summary(text: str, low: str, analysis_data: dict) -> dict:
    # Context-aware rules first (need analysis_data or regex groups), in priority order.
    if "this is not python source code" in low:
        return {
            "type": "not_python_code",
            "suggested_next_step": "Send Python statements in `query`. The error line says what was received.",
        }

    if "is not allowed in python_repl_tool" in low:
        return {
            "type": "blocked_call",
            "suggested_next_step": (
                "The cell was rejected before it ran, so nothing was computed. Follow the alternative named in "
                "the error line and send the whole cell again."
            ),
        }

    if "syntax error before execution" in low or "syntaxerror:" in low:
        return {
            "type": "syntax_error",
            "suggested_next_step": (
                "Correct the exact reported syntax line before doing any more data "
                "discovery. If this was a long report cell, split the retry into "
                "focused experiment-owned stages: publish validated metrics first, "
                "then generate plots/PDFs from those saved results."
            ),
        }

    if ("filenotfounderror" in low or "no such file" in low) and re.search(
        r"\.(?:mp4|avi|mov|mkv|webm)(?![\w.])", low
    ):
        return {
            "type": "video_path_not_resolved",
            "suggested_next_step": (
                "Resolve the registered video first with `video_path = resolve_video_path(video_ref)`; "
                "then pass that absolute path to imageio/cv2. For individual frames, prefer "
                "`load_video_frame(video_path=video_ref, frame_index=i)`."
            ),
        }

    missing_module = re.search(r"No module named ['\"]([^'\"]+)['\"]", text)
    if missing_module and missing_module.group(1) in INTERNAL_REPL_MODULE_NAMES:
        return {
            "type": "unavailable_repl_module",
            "module": missing_module.group(1),
            "suggested_next_step": (
                "Do not import `analysis_sdk`; python_repl_tool pre-binds `analysis_sdk` "
                "and helper functions such as select_tracking_datasets(), load_tracking_dataset(), "
                "load_video_frame(), and publish_result(). Call those helpers directly."
            ),
        }

    if "'x' must be finite" in text or "check for nan or inf values" in low:
        return {
            "type": "nonfinite_query_points",
            "suggested_next_step": (
                "A spatial query received NaN/inf coordinates. Before cKDTree.query or distance "
                "queries, use `valid = np.isfinite(points).all(axis=1)`, query only valid rows, "
                "and fill invalid-frame outputs with np.nan."
            ),
        }

    missing_label = _missing_label_error(text)
    if missing_label:
        missing, available = missing_label
        suggestion = _suggest_label_match(missing, available)
        return {
            "type": "missing_tracking_label",
            "missing_label": missing,
            "available_labels": available,
            "suggested_label": suggestion,
            "suggested_next_step": (
                f"Use the exact loaded tracking label `{suggestion}`."
                if suggestion
                else "Choose one of the available loaded tracking labels before indexing coordinates."
            ),
        }

    if "too many values to unpack" in text or "not enough values to unpack" in text:
        if "load_tracking_dataset" in low:
            return {
                "type": "tracking_dataset_dict_unpack_error",
                "suggested_next_step": (
                    "load_tracking_dataset(record) returns a dictionary, not a tuple. "
                    "Use ds = load_tracking_dataset(record), then coords_3d = ds['coords_3d'], "
                    "label_indices = ds['label_indices'], and fps = ds['fps']. "
                    "Do not add or remove tuple variables; use dictionary keys."
                ),
            }
        if any(
            marker in low
            for marker in (
                "pointing",
                "get_pointing_point",
                "get_pointing_line",
                "xy_px",
            )
        ):
            return {
                "type": "point_or_shape_unpack_error",
                "suggested_next_step": (
                    "Do not unpack raw pointing metadata. Use list_pointing_points(), "
                    "get_pointing_point(label)['xy_px'], or "
                    "get_pointing_line(left_label, right_label)['xy_px']."
                ),
            }
        return {
            "type": "sequence_unpack_error",
            "suggested_next_step": (
                "The loop or assignment expects a different number of values than each "
                "item contains. Inspect one item and its length, then make the assignment "
                "match that structure."
            ),
        }

    if ("not in index" in text and "KeyError" in text) or ("sort_values" in text and "KeyError" in text):
        return {
            "type": "dataframe_missing_columns",
            "analysis_context_keys": _analysis_context_keys(analysis_data),
            "suggested_next_step": (
                "The DataFrame does not contain the columns the code selected or sorted by. "
                "Print df.shape and list(df.columns), check whether metric_rows/rows is empty or rows were skipped, "
                "and use select_tracking_datasets()/load_tracking_dataset() for tracking coordinates. "
                "For per-video pointing landmarks, use list_pointing_runs() and load_pointing_points_for_video(video). "
                "Tracking coordinate .npy files may be flat 2D arrays shaped (frames, labels*2); "
                "load_tracking_dataset() exposes coords_3d safely."
            ),
        }

    missing_key = re.search(r"KeyError: ['\"]([^'\"]+)['\"]", text)
    if missing_key:
        key = missing_key.group(1)
        if " " in key.strip():
            # Loader helpers raise KeyError with a full guidance sentence as the
            # "key". Surface that sentence verbatim instead of mangling it into
            # a missing-key lookup.
            line = next(
                (
                    stripped
                    for stripped in (raw.strip() for raw in reversed(text.splitlines()))
                    if stripped.startswith("KeyError")
                ),
                "",
            )
            sentence = line[len("KeyError:") :].strip().strip("\"'") or key
            return {
                "type": "no_matching_data",
                "suggested_next_step": sentence,
            }
        return _missing_key_summary(key, analysis_data)

    undefined_name = re.search(r"NameError: name ['\"]([^'\"]+)['\"] is not defined", text)
    if undefined_name:
        name = undefined_name.group(1)
        if name in _UNAVAILABLE_HELPER_HINTS:
            return {
                "type": "unavailable_repl_helper",
                "name": name,
                "suggested_next_step": _UNAVAILABLE_HELPER_HINTS[name],
            }
        return {
            "type": "undefined_variable",
            "name": name,
            "suggested_next_step": (
                "Recreate needed references in the same REPL cell instead of relying on a prior printed value. "
                "For tracking, use `record = get_accepted_tracking_dataset(video); "
                "dataset = load_tracking_dataset(record)`."
            ),
        }

    if "NoneType" in text and ("PathLike" in text or "expected str, bytes or os.pathlike" in low):
        context = state_store.read_memory(analysis_data)
        artifacts = context.get("artifacts") or []
        artifact_kinds = sorted(
            {str(a.get("kind")) for a in artifacts if isinstance(a, dict) and a.get("kind")}
        )
        return {
            "type": "missing_path",
            "artifact_kinds": artifact_kinds,
            "suggested_next_step": "Resolve a path with resolve_artifact() or use load_tracking_dataset/load_pointing_mask.",
        }

    if "JSONDecodeError" in text or "Unterminated string" in text:
        return {
            "type": "invalid_json_content",
            "suggested_next_step": (
                "The text being parsed is not valid JSON — often a truncated stored LLM "
                "response. Print len(raw) and raw[-200:] to inspect the tail; if it is cut "
                "off mid-string, treat the record as incomplete instead of retrying the "
                "same json.loads()."
            ),
        }

    module_attr = re.search(
        r"AttributeError: module ['\"]([^'\"]+)['\"] has no attribute ['\"]([^'\"]+)['\"]",
        text,
    )
    if module_attr:
        module_name, attribute = module_attr.group(1), module_attr.group(2)
        version = _installed_version(module_name)
        return {
            "type": "library_api_mismatch",
            "module": module_name,
            "attribute": attribute,
            "installed_version": version,
            "suggested_next_step": (
                f"`{module_name}.{attribute}` does not exist in the installed "
                f"{module_name}" + (f" {version}" if version else "") + ". "
                "Use the equivalent API for this version (e.g. np.trapz instead of "
                "np.trapezoid on numpy 1.x); this is an API mismatch, not a data problem."
            ),
        }

    if "'NoneType' object has no attribute 'shape'" in text:
        return {
            "type": "empty_image_or_failed_read",
            "suggested_next_step": (
                "An image/frame read returned None (missing path or unreadable file), and "
                "the code used it like an array. Verify the path exists — prefer "
                "resolve_artifact() or load_video_frame() — and guard for None before .shape."
            ),
        }

    # Plain substring/regex rules.
    for predicate, summary in _SIMPLE_ERROR_RULES:
        if predicate(text, low):
            return dict(summary)

    return {
        "type": "runtime_error",
        "suggested_next_step": (
            "This is an ordinary code bug, not a data-discovery problem. Read the error "
            "line, fix the failing expression, and re-run only the failed stage. Call "
            "list_data()/list_artifacts() only if the error is about missing data."
        ),
    }


def _last_error_line(error_text: str) -> str:
    lines = [line.strip() for line in str(error_text or "").splitlines() if line.strip()]
    for line in reversed(lines):
        if not line.startswith("File ") and not line.startswith("Traceback"):
            return line
    return lines[-1] if lines else "Unknown Python error"


def _short_error_line(error_text: str, max_chars: int = 600) -> str:
    line = " ".join(_last_error_line(error_text).split())
    if len(line) <= max_chars:
        return line
    return line[:max_chars].rstrip() + "... [truncated; full error saved in python_repl log]"
