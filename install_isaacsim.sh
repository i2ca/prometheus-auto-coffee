#!/usr/bin/env bash
# Optional Isaac installation for Linux x86_64. Never install Kit into .venv.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f ../UnifoLM-WLA-Prometheus/lw_cafe/objetos_usd/copo.usda ]; then
    echo "Missing the sibling UnifoLM-WLA-Prometheus/lw_cafe assets." >&2
    exit 1
fi
command -v uv >/dev/null || { echo "Install uv first. See docs/isaacsim.md" >&2; exit 1; }
export UV_HTTP_TIMEOUT=600
python=.cache/isaac-env/bin/python
if [ ! -x "$python" ]; then
    uv venv --seed --python 3.11 .cache/isaac-env
fi
"$python" tools/isaac_assets.py
if ! "$python" -c 'import ctypes; ctypes.CDLL("libxml2.so.2")' 2>/dev/null; then
    bash tools/isaac_compat.sh
fi
echo "Review the NVIDIA Omniverse license before installing Isaac Sim."
echo "https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html"
uv pip install --python "$python" --torch-backend=cu128 'setuptools==75.8.0' 'wheel==0.45.1' \
    'torch==2.7.0+cu128' 'torchvision==0.22.0+cu128' 'torchaudio==2.7.0+cu128'
mkdir -p .cache/isaac-download
"$python" -m pip install --timeout 600 --prefer-binary --find-links .cache/isaac-download \
    --extra-index-url https://pypi.nvidia.com 'isaacsim[all,extscache]==5.0.0.0'
"$python" -m pip check
# Kit asks the operator on the first import. No automatic license acceptance.
"$python" -c 'from isaacsim import SimulationApp; print("Isaac Sim is installed.")'
