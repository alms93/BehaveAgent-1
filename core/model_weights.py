"""Content checks for downloaded and locally trained model weights."""

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen


def weights_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _verify_existing(path: Path, expected: str) -> Path:
    if weights_sha256(path) != expected:
        raise FileExistsError(f"{path} contains different weights. Move it before downloading.")
    return path


def download_weights(url: str, path: Path, sha256: str) -> Path:
    """Expose a checkpoint to readers only after verifying its full digest."""
    if path.exists():
        return _verify_existing(path, sha256)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part") as tmp:
        with urlopen(url, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                tmp.write(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch for {path.name}. Download discarded.")
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            # Another process may have finished installing the same weights.
            return _verify_existing(path, sha256)
    return path
