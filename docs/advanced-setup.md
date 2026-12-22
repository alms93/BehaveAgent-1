# Advanced setup

Run these commands from the BehaveAgent folder after the main installation.

## Segmentation weights

Restart BehaveAgent after you change weights, and record the SHA-256 of the
weights with your results, because other weights can produce different masks.

**Public SAM 2.1.** Download the weights released by Meta. The command checks
the file and never replaces a different one.

```bash
./behaveai/bin/python -m neurosam.checkpoint large
```

For a smaller model, replace `large` with `tiny`, `small` or `base_plus`. Copy
the printed `NEUROSAM_CHECKPOINT` line into `config.env`.

**Fine-tuned weights.** This works for NEUROSAM and other SAM 2.1 weights. Set the path and the model size in `config.env`. Relative
paths start in the BehaveAgent folder.

```dotenv
NEUROSAM_CHECKPOINT=neurosam/checkpoints/custom.pt
NEUROSAM_ARCHITECTURE=large
```

## Optional components

| Component | Use | Command |
| --- | --- | --- |
| Molmo | Labels frames on your GPU, without a Google key. Read the model's remote code before you enable it. | `./behaveai/bin/python -m pip install -r requirements/molmo.txt` |
| Real-ESRGAN | Enlarges small animals before labeling. | `./behaveai/bin/python -m pip install --no-build-isolation -r requirements/superres.txt` |
| Test suite | Runs the tests. | `./install.sh --dev` |

Molmo, Real-ESRGAN and the tracking backbones can download files on first use.
Run them once before you work offline.

## CUDA extension

NEUROSAM works without this extension. It fills small holes in masks. You need a
CUDA 12.8 toolkit with `nvcc`, a C++ compiler and `python3.12-dev`. Set
`CUDA_HOME` if the toolkit is in a custom folder.

```bash
./behaveai/bin/python -m pip install -r requirements/cuda-build.txt
./behaveai/bin/python -m neurosam.build_extension
```

## Manual configuration

```bash
test -e config.env || install -m 600 config.env.example config.env
```

Set only the values you need, and leave `config.env.example` blank.
