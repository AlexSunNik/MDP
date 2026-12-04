#!/usr/bin/env bash
# Step 1: MDP pruning of DeiT-Base (distilled) on ImageNet under a latency (or FLOPs) target.
# Usage: DATA_PATH=/path/to/imagenet OUTPUT_DIR=/path/to/results LATENCY_TARGET=0.54 bash scripts/prune.sh
#   LATENCY_TARGET : fraction of the dense model's latency to keep (e.g. 0.54, 0.50, 0.39, 0.19)
#   LUT_TYPE       : "latency" (default) or "flops" for FLOPs-constrained pruning
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_PATH=${DATA_PATH:?set DATA_PATH to the ImageNet root}
OUTPUT_DIR=${OUTPUT_DIR:-./results}
LATENCY_TARGET=${LATENCY_TARGET:-0.54}
LUT_TYPE=${LUT_TYPE:-latency}
NGPUS=${NGPUS:-4}

NAME_EXT=80x200_lr1e-5
[ "$LUT_TYPE" = "flops" ] && NAME_EXT=FLOPs_${NAME_EXT}

python -m torch.distributed.launch --nproc_per_node=${NGPUS} --use_env prune.py \
    --model deit_base_distilled_patch16_224 --pretrained \
    --data-path ${DATA_PATH} --data-set IMNET --input-size 224 \
    --output_dir ${OUTPUT_DIR} --name_ext ${NAME_EXT} \
    --epochs 50 --batch-size 128 --num_workers 10 --lr 1e-5 --amp --seed 1 --dist-eval \
    --distillation-type hard --kl_loss_coeff=100000 --original_loss_coeff=1.0 --student_eval=True \
    --pruning --pruning_config=configs/mdp_deit.json --prune_per_iter=32 --prune_dict '{"Global":39000}' \
    --interval_prune 200 --pruning_steps 80 \
    --latency_regularization 5e-4 --latency_target ${LATENCY_TARGET} \
    --latency_look_up_table luts/latency_head.json --lut_dir luts --lut_type ${LUT_TYPE} \
    --pruning_exit
