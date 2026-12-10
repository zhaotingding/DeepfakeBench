#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
nohup python -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" \
    training/train.py --ddp "$@" > my_output.log 2>&1 &
