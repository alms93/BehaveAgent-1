"""Checkpoint selection shared by image and video segmentation.

Downloading a public model is an explicit setup step. Custom files are never
overwritten or silently replaced with a different set of weights.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from core.model_weights import download_weights

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "sam2.1_hiera_large.pt"
_CONFIG_SUFFIX = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}

# LFS SHA-256 digests published by facebook/sam2.1-hiera-* on Hugging Face.
_SHA256 = {
    "tiny": "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
    "small": "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38",
    "base_plus": "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5",
    "large": "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
}


def checkpoint_path(override: str | Path | None = None) -> Path:
    """Resolve config paths relative to the checkout and caller paths as supplied."""
    if override:
        return Path(override).expanduser().absolute()
    configured = os.environ.get("NEUROSAM_CHECKPOINT", "").strip()
    if not configured:
        return DEFAULT_CHECKPOINT
    return ROOT.parent / Path(configured).expanduser()


def require_checkpoint(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Missing segmentation weights at {candidate}. "
            "Set NEUROSAM_CHECKPOINT to a local file or run "
            "'python -m neurosam.checkpoint large' for public SAM 2.1 weights."
        )
    return candidate


def infer_checkpoint_architecture(checkpoint_name: str) -> str | None:
    name = checkpoint_name.lower()
    for label in _CONFIG_SUFFIX:
        if label in name:
            return label
    return "base_plus" if "base" in name else None


def infer_config_path(path: str | Path) -> str:
    """Return a Hydra config name relative to the bundled sam2 package."""
    arch = os.environ.get("NEUROSAM_ARCHITECTURE", "").strip().lower().replace("-", "_")
    arch = arch or infer_checkpoint_architecture(Path(path).name)
    if arch not in _CONFIG_SUFFIX:
        raise ValueError(
            "Cannot determine the model size. Set NEUROSAM_ARCHITECTURE to "
            "tiny, small, base_plus or large to match your checkpoint."
        )
    return f"configs/sam2.1/sam2.1_hiera_{_CONFIG_SUFFIX[arch]}.yaml"


def download(variant: str) -> Path:
    """Install a verified public checkpoint without clobbering local weights."""
    filename = f"sam2.1_hiera_{variant}.pt"
    repo = "sam2.1-hiera-" + variant.replace("_", "-")
    url = f"https://huggingface.co/facebook/{repo}/resolve/main/{filename}"
    return download_weights(url, CHECKPOINT_DIR / filename, _SHA256[variant])


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a public SAM 2.1 checkpoint.")
    parser.add_argument("variant", choices=tuple(_SHA256))
    args = parser.parse_args()
    try:
        destination = download(args.variant)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Verified {destination.name}. To select these weights, set this in config.env")
    print(f"NEUROSAM_CHECKPOINT={destination.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
