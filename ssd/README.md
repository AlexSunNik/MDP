# MDP: Multi-Dimensional Pruning for SSD

This folder contains the implementation of **Multi-Dimensional Pruning (MDP)** for 2D object detection: SSD512 with a ResNet50 backbone on PASCAL VOC (Section 4.3 and Figure 3 of the paper).

MDP prunes channels and whole residual blocks of the backbone together, under a latency budget. Latency comes from a lookup table (LUT) profiled on the target GPU. The choice of what to prune is solved as a Mixed-Integer Nonlinear Program (MINLP).

## 📊 Results (SSD512-RN50, PASCAL VOC)

Speedup is measured on an NVIDIA TITAN V and is relative to the dense model.

| Model | `PRUNE_RATIO` | mAP | Speedup |
|---|---|---|---|
| SSD512-RN50 (dense) | – | 78.0 | 1.00× |
| MDP | 0.7 | 80.0 | 1.84× |
| MDP | 0.8 | 79.2 | 2.14× |

See Figure 3 of the paper for the full speed vs. mAP Pareto frontier.

## 🚀 Setup

### 1. Environment

**Option A: Docker.** Build the image from the provided [Dockerfile](Dockerfile).

**Option B: virtual environment.**

```bash
pip install -r requirements.txt
```

[NVIDIA APEX](https://github.com/NVIDIA/apex#quick-start) is **required** for training: `optimizer.py` uses `apex.amp` and apex's `DistributedDataParallel`.

**MINLP solver.** The MINLP is solved with Pyomo's MindtPy, using GLPK for the linear subproblems and IPOPT for the nonlinear subproblems:

```bash
apt install -y gcc libglpk-dev glpk-utils
conda install -c conda-forge ipopt
```

> 💡 To check the solver setup, run the [Pyomo MindtPy example](https://pyomo.readthedocs.io/en/6.8.0/contributed_packages/mindtpy.html).

### 2. Download the required assets

- **Dense SSD512-RN50 checkpoint**, the starting point for pruning: [Google Drive](TODO-add-link)
- **Latency LUT** (`cudnn_v7.4_conv_LUT_repeat_100_step_2_scope_2048_batch64_forward_ssd512_resnet50.pkl`), pre-recorded on a TITAN V GPU: [Google Drive](TODO-add-link)
- **PASCAL VOC 2007 + 2012**: download both into a `VOCdevkit/` folder, then build the json data lists:

```bash
VOC_ROOT=/path/to/VOCdevkit OUT_DIR=/path/to/voc_json bash scripts/prepare_voc.sh
```

## 🏃‍♂️ Running MDP

Run every command from this `ssd/` folder. The scripts read their paths from environment variables.

### Prune + finetune

```bash
DATA_DIR=/path/to/voc_json \
DENSE_CKPT=/path/to/dense_ssd512.pth \
LUT_FILE=/path/to/cudnn_v7.4_conv_LUT_repeat_100_step_2_scope_2048_batch64_forward_ssd512_resnet50.pkl \
PRUNE_RATIO=0.7 \
bash scripts/train_mdp.sh
```

- `PRUNE_RATIO` is the fraction of the dense model's estimated latency to **remove**: `0.7` and `0.8` give the two rows of the table above. Raise it for a faster, smaller model.
- The script starts from the dense checkpoint, prunes the backbone between epochs `PRUNE_START`=0 and `PRUNE_END`=200, and keeps training to epoch 900. The default is 8 GPUs (`GPUS`).
- Outputs go to `${OUTPUT_DIR}/<timestamp>/` (default `./results/<timestamp>/`):
  - `VOC_checkpoints/epoch_*.pth`: training checkpoints
  - `layer_masks.pkl`: the final pruning masks
  - `net_final_clean.pth`: the final model
  - `*_solver_inputs.pkl`, `*_pruned_mask.pkl`: per-step MINLP inputs and results, for analysis

**Related files**
- `optimizer.py`: training loop that calls the pruning step
- `prune/latency_targeted_pruning.py`: MDP latency model and MINLP formulation (Pyomo)
- `prune/mdp_func.py`, `prune/pruning.py`: importance scores for channels and blocks

### Evaluate (mAP)

```bash
DATA_DIR=/path/to/voc_json RUN_DIR=./results/<timestamp> bash scripts/eval.sh
```

This evaluates every checkpoint in `RUN_DIR/VOC_checkpoints`. To restrict it to a range of epochs, pass `EXTRA_ARGS="-s <start> -e <end>"`.

### Measure latency of a pruned model

```bash
python measure_latency.py --mask ./results/<timestamp>/layer_masks.pkl --batch-size 1
```

The script physically removes the pruned channels and blocks from the backbone, resizes the SSD head to match, and reports inference time, FPS and MACs.

## 📁 Code structure

```
ssd/
├── train.py                 # entry point: MDP pruning + finetuning (spawns one process per GPU)
├── optimizer.py             # training loop and pruning schedule
├── eval.py                  # Pascal VOC mAP evaluation
├── measure_latency.py       # build the physically pruned model from layer_masks.pkl and time it
├── prune/                   # MDP latency modeling, MINLP solver and importance scores
├── ssd_models/              # SSD300/512 with VGG/ResNet backbones
├── configs/                 # pruning groups, layer structure, feature-map sizes and group sizes for ResNet50
├── datasets/, utils/, layers/, losses.py, masking.py
├── tools/create_voc_data_lists.py
└── scripts/                 # prepare_voc / train_mdp / eval launch scripts
```

## 🙏 Acknowledgements

This code builds on [HALP](https://arxiv.org/abs/2210.06659) and its SSD detection pipeline.
