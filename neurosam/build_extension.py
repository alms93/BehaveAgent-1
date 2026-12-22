"""Build SAM 2's optional CUDA mask post-processor in this checkout."""

from __future__ import annotations

import os
import sysconfig
import tempfile
from pathlib import Path


def main() -> None:
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    if not torch.cuda.is_available():
        raise SystemExit("This build requires a CUDA-enabled PyTorch environment and GPU.")
    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin" / "nvcc").is_file():
        raise SystemExit("Install the matching CUDA toolkit and set CUDA_HOME to its root.")
    package = Path(__file__).resolve().parent / "sam2"
    target = package / ("_C" + sysconfig.get_config_var("EXT_SUFFIX"))
    with tempfile.TemporaryDirectory(dir=package, prefix=".build-") as build_dir:
        extension = load(
            name="_C",
            sources=[str(package / "csrc" / "connected_components.cu")],
            build_directory=build_dir,
            verbose=True,
        )
        mask = torch.zeros((1, 1, 8, 8), device="cuda", dtype=torch.uint8)
        mask[:, :, 1:3, 1:3] = 1
        _, counts = extension.get_connected_componnets(mask)
        if not torch.equal(counts, mask.int() * 4):
            raise RuntimeError("CUDA connected-components self-test failed.")
        os.replace(extension.__file__, target)
    print(f"Built and verified {target.name}")


if __name__ == "__main__":
    main()
