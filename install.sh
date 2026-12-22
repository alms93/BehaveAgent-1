#!/usr/bin/env bash
# Install the CLI and desktop app in a checkout-local virtual environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

case "${1:-}" in
    --help|-h)
        echo "Usage: ./install.sh [--dev]"
        echo "Creates behaveai/ with Python 3.12 and verifies PyTorch CUDA."
        exit 0 ;;
    --dev) requirements=requirements/dev.txt ;;
    "") requirements=requirements.txt ;;
    *) echo "Unknown option. See ./install.sh --help." >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    echo "Too many arguments. See ./install.sh --help." >&2
    exit 2
fi

python=behaveai/bin/python
if [[ ! -x "$python" ]]; then
    if [[ -e behaveai ]]; then
        echo "behaveai/ already exists without a Python executable. Move it aside before installing." >&2
        exit 1
    fi
    python3.12 -m venv behaveai
fi
if [[ ! -f behaveai/pyvenv.cfg ]]; then
    echo "Expected a virtual environment under behaveai/." >&2
    exit 1
fi
"$python" -c 'import sys
if sys.version_info[:2] != (3, 12):
    sys.exit("Please create the behaveai environment with Python 3.12.")'
"$python" -m pip install --upgrade pip
"$python" -m pip install -r "$requirements"
"$python" -m pip check
"$python" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("Packages installed, but CUDA is unavailable. Check the NVIDIA driver and GPU visibility.")
torch.ones(1, device="cuda").sum().item()
print("CUDA ready on", torch.cuda.get_device_name(0))
PY
./behaveagent --help > /dev/null
printf '%s\n' 'Run ./behaveagent or ./behaveagent --gui.' \
  'See README.md to configure providers and select segmentation weights.'
