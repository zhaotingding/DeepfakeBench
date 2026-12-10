#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
python -m pip install "pip>=25.3"
python -m pip install --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}" torch==2.5.1 torchvision==0.20.1
python -m pip install --build-constraint "$root/environment/build-constraints.txt" --requirement "$root/environment/requirements.txt"
python -m pip check
