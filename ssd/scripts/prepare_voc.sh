#!/usr/bin/env bash
# Build the train/test json lists used by train.py / eval.py from VOC2007 + VOC2012.
# Usage: VOC_ROOT=/path/to/VOCdevkit OUT_DIR=/path/to/voc_json bash scripts/prepare_voc.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VOC_ROOT=${VOC_ROOT:?set VOC_ROOT to the VOCdevkit directory (containing VOC2007/ and VOC2012/)}
OUT_DIR=${OUT_DIR:?set OUT_DIR to where the json lists should be written}
mkdir -p ${OUT_DIR}
python tools/create_voc_data_lists.py ${VOC_ROOT}/VOC2007/ ${VOC_ROOT}/VOC2012/ ${OUT_DIR}/
