"""Complete on-disk payloads backing the SDK's compact published-result records."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from core.artifact_paths import experiment_root, memory_dir


def _json_value(value: Any, nonfinite: list | None = None) -> Any:
    """Preserve supported values. JSON has no NaN or infinity, so those become null and are counted."""
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist(), nonfinite)
    if isinstance(value, np.generic):
        return _json_value(value.item(), nonfinite)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Published result mappings require string keys.")
        return {key: _json_value(child, nonfinite) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(child, nonfinite) for child in value]
    if isinstance(value, float) and not math.isfinite(value):
        if nonfinite is not None:
            nonfinite.append(value)
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    import pandas as pd

    if isinstance(value, pd.DataFrame):
        return {"type": "dataframe", **_json_value(value.to_dict(orient="split"), nonfinite)}
    if isinstance(value, pd.Series):
        return {
            "type": "series",
            "name": _json_value(value.name, nonfinite),
            "index": _json_value(value.index.tolist(), nonfinite),
            "data": _json_value(value.tolist(), nonfinite),
        }
    raise TypeError(
        f"Unsupported published result value: {type(value).__name__}. Convert it to JSON-compatible data first."
    )


def save_payload(analysis_data: dict, record: dict) -> dict:
    # Serialize before creating a file or changing the in-memory revision.
    nonfinite: list[float] = []
    payload = _json_value(record, nonfinite)
    if nonfinite:
        payload["nonfinite_values_stored_as_null"] = len(nonfinite)
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    directory = memory_dir(analysis_data, "published_results").resolve()
    if not directory.is_relative_to(experiment_root(analysis_data).resolve()):
        raise ValueError("Published results must stay within the experiment root.")
    fd, name = tempfile.mkstemp(prefix="result_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(body)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    saved = {"result_path": name, "result_sha256": hashlib.sha256(body).hexdigest(), "payload_complete": True}
    if nonfinite:
        saved["nonfinite_values_stored_as_null"] = len(nonfinite)
    return saved


def load_payload(analysis_data: dict, record: dict) -> dict:
    if not record.get("result_path"):
        raise ValueError(
            "This historical published result is only a preview. Read its original artifact or REPL log; a complete payload was not stored."
        )
    path = Path(record["result_path"]).resolve()
    if not path.is_relative_to(experiment_root(analysis_data).resolve()):
        raise ValueError("Published result path leaves the experiment root.")
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != record.get("result_sha256"):
        raise ValueError("Published result payload changed since publication.")
    full = json.loads(body)
    if (
        not isinstance(full, dict)
        or full.get("id") != record.get("id")
        or full.get("revision") != record.get("revision")
    ):
        raise ValueError("Published result payload does not match its record.")
    return {**full, **{key: record[key] for key in ("result_path", "result_sha256", "payload_complete")}}
