"""Publish complete files shared by the app and its workers."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, TextIO


@contextmanager
def atomic_output_path(path: str | Path) -> Iterator[Path]:
    """Stage a filename-based encoder beside its target, retaining the format suffix."""
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".ba-", suffix=Path(path).suffix, dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        if destination.is_file():
            temporary.chmod(stat.S_IMODE(destination.stat().st_mode))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_save_array(path: str | Path, array: Any, *, append_extension: bool = True) -> Path:
    """Save a NumPy array and return the actual path, including any added extension.

    Review queues reserve an exact filename. Other callers use NumPy's default
    convention of adding .npy when the destination has a different suffix.
    """
    import numpy as np

    destination = Path(path)
    if append_extension and not destination.name.endswith(".npy"):
        destination = destination.with_name(destination.name + ".npy")
    with atomic_output_path(destination) as temporary, temporary.open("wb") as handle:
        np.save(handle, array)
    return destination


@contextmanager
def atomic_text_writer(path: str | Path, *, sync: bool = True) -> Iterator[TextIO]:
    """Keep the last successful revision until the new file is ready to publish."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=".ba-",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    )
    try:
        with stream:
            yield stream
            if sync:
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(stream.name, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(stream.name)
        raise


def atomic_write_json(
    path: str | Path,
    payload: Any,
    *,
    newline: bool = True,
    sync: bool = True,
    indent: int | None = 2,
    **json_options: Any,
) -> None:
    """Publish JSON in the caller's format using a same-directory rename."""
    with atomic_text_writer(path, sync=sync) as stream:
        json.dump(payload, stream, indent=indent, **json_options)
        if newline:
            stream.write("\n")
