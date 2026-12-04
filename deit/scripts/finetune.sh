#!/usr/bin/env bash
# Step 2: finetune the pruned model with hard distillation.
# Usage: DATA_PATH=/path/to/imagenet PRUNED_DIR=/path/to/results/global_prune_... bash scripts/finetune.sh
#   PRUNED_DIR : the directory written by scripts/prune.sh (contains pruned_checkpoint.pth)
# The finetuned checkpoint is written to ${PRUNED_DIR}/ft_dense_${EPOCHS}_lr_0.0002_a_0.5_T_20.0/ft_checkpoint.pth
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_PATH=${DATA_PATH:?set DATA_PATH to the ImageNet root}
PRUNED_DIR=${PRUNED_DIR:?set PRUNED_DIR to the output directory of scripts/prune.sh}
EPOCHS=${EPOCHS:-300}
NGPUS=${NGPUS:-8}

python -m torch.distributed.launch --nproc_per_node=${NGPUS} --use_env finetune.py \
    --model deit_base_distilled_patch16_224 --pretrained \
    --data-path ${DATA_PATH} --data-set IMNET --input-size 224 \
    --finetune ${PRUNED_DIR} \
    --epochs ${EPOCHS} --batch-size 144 --num_workers 10 --lr 0.0002 --amp --seed 1 --dist-eval \
    --distillation-type hard --distillation-alpha 0.5 --distillation-tau 20.0 \
    --kl_loss_coeff=100000 --original_loss_coeff=1.0
