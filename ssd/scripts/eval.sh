#!/usr/bin/env bash
# Evaluate (mAP) the checkpoints written by train.py.
# Usage: DATA_DIR=/path/to/voc_json RUN_DIR=./results/<timestamp> bash scripts/eval.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR=${DATA_DIR:?set DATA_DIR to the json lists from scripts/prepare_voc.sh}
RUN_DIR=${RUN_DIR:?set RUN_DIR to the timestamped output directory of train.py}
python eval.py --model SSD512 --arch resnet50 --data-dir ${DATA_DIR} --checkpoint-dir ${RUN_DIR}/VOC_checkpoints \
    --gpus ${GPUS:-8} --print-stats ${EXTRA_ARGS:-}
