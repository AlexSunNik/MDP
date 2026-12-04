#!/usr/bin/env bash
# MDP pruning + finetuning of SSD512-ResNet50 on Pascal VOC, starting from a dense checkpoint.
# Pruning happens between epochs PRUNE_START and PRUNE_END; training then continues to epoch 900.
# Usage: DATA_DIR=/path/to/voc_json DENSE_CKPT=/path/to/dense_ssd512.pth LUT_FILE=/path/to/lut.pkl \
#        PRUNE_RATIO=0.7 bash scripts/train_mdp.sh
#   PRUNE_RATIO : fraction of the dense model's (LUT-estimated) latency to remove
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_DIR=${DATA_DIR:?set DATA_DIR to the json lists from scripts/prepare_voc.sh}
DENSE_CKPT=${DENSE_CKPT:?set DENSE_CKPT to the dense SSD512-RN50 checkpoint}
LUT_FILE=${LUT_FILE:?set LUT_FILE to the SSD512-RN50 latency lookup table}
OUTPUT_DIR=${OUTPUT_DIR:-./results}
PRUNE_RATIO=${PRUNE_RATIO:-0.7}
PRUNE_START=${PRUNE_START:-0}
PRUNE_END=${PRUNE_END:-200}
GPUS=${GPUS:-8}

python train.py \
    --model ssd512 --arch resnet50 --data-dir ${DATA_DIR} --gpus ${GPUS} \
    --load-ckpt ${DENSE_CKPT} --lut-file ${LUT_FILE} --output-dir ${OUTPUT_DIR} \
    --coarse-pruning --backbone-only --reg-conf configs/resnet50_backbone.json \
    --method 26 --prune-ratio ${PRUNE_RATIO} --prune-start ${PRUNE_START} --prune-end ${PRUNE_END} \
    --epochs 900 --batch-size 128
