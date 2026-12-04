#!/usr/bin/env bash
# Step 3: evaluate a finetuned pruned model on ImageNet val.
# Usage: DATA_PATH=/path/to/imagenet CKPT=/path/to/ft_checkpoint.pth bash scripts/eval.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_PATH=${DATA_PATH:?set DATA_PATH to the ImageNet root}
CKPT=${CKPT:?set CKPT to a finetuned checkpoint (ft_checkpoint.pth)}

python eval.py --finetune ${CKPT} --data-path ${DATA_PATH} --batch-size 256
