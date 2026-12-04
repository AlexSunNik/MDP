# MDP: Multi-Dimensional Pruning for StreamPETR

This folder contains the implementation of **Multi-Dimensional Pruning (MDP)** for multi-view 3D object detection: the ResNet50 image backbone of [StreamPETR](https://github.com/exiawsh/StreamPETR) on nuScenes.

MDP prunes channels and whole residual blocks of the backbone together, under a latency budget. Latency comes from a lookup table (LUT) profiled on an RTX 3090 at batch size 1 (6 camera views). Pruning runs inside StreamPETR's mmdetection3d training loop as an `mmcv` hook.

## 📊 Results

Starting from the released dense StreamPETR (R50, 428 queries, NuImg-pretrained, 60 epochs), MDP gives a faster **and** more accurate model:

| Model | mAP | Speedup |
|---|---|---|
| StreamPETR-R50 (dense) | 0.449 | 1.00× |
| MDP | 0.451 | 1.18× |

## 📦 What is in this folder

This folder does **not** contain a copy of StreamPETR. It holds only what MDP adds on top of it:

```
streampetr/
├── setup_streampetr.sh       # clones StreamPETR at commit a732df7 and installs everything below into it
├── patches/streampetr_a732df7_mdp.patch
│                             # registers the MDP hook in mmdet_train.py when the config has `mdp_prune`;
│                             # makes the flash-attn import optional
├── prune/                    # MDP pruning code
│   ├── prune.py              # PruneHook: importance accumulation, pruning schedule and masking
│   ├── latency_targeted_pruning.py  # latency model and MINLP formulation (Pyomo)
│   ├── mdp_func.py, pruning.py      # channel/block importance
│   └── configs/, group_size/, net_structure/  # ResNet50 group structure and feature-map sizes
└── configs/stream_petr_r50_704_bs2_seq_428q_nui_60e_mdp.py   # MDP training config
```

## 🚀 Setup

### 1. Install StreamPETR + MDP

```bash
bash setup_streampetr.sh            # creates ./StreamPETR (pass another directory as the first argument)
cd StreamPETR
```

Then set up the environment by following StreamPETR's [setup guide](https://github.com/exiawsh/StreamPETR/blob/a732df7/docs/setup.md) (PyTorch, mmcv-full 1.6.0, mmdet 2.28.2, mmdet3d 1.0.0rc6). flash-attn is **not** needed: the MDP config uses the standard attention implementation.

On top of that, install the MINLP solver stack:

```bash
pip install pyomo "pulp<3"
apt install -y gcc libglpk-dev glpk-utils
conda install -c conda-forge ipopt
```

> `pulp` must be 2.x: pulp 3 no longer exports `LpStatus`, which `prune/latency_targeted_pruning.py` imports.

### 2. Data

Prepare nuScenes in `./data/nuscenes/` following StreamPETR's [data preparation guide](https://github.com/exiawsh/StreamPETR/blob/a732df7/docs/data_preparation.md).

### 3. Checkpoints and LUT

Put these in `StreamPETR/ckpts/`:

| File | Source |
|---|---|
| `stream_petr_r50_flash_704_bs2_seq_428q_nui_60e.pth` | dense StreamPETR, from the [StreamPETR release](https://github.com/exiawsh/storage/releases/download/v1.0/stream_petr_r50_flash_704_bs2_seq_428q_nui_60e.pth) |
| `cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth` | NuImages-pretrained backbone referenced by the config, from [OpenMMLab](https://download.openmmlab.com/mmdetection3d/v0.1.0_models/nuimages_semseg/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth) |
| `streampetr_3090_lut_32.pkl` | MDP latency LUT (RTX 3090): [Google Drive](TODO-add-link) |

## 🏃‍♂️ Running MDP

Run this from the `StreamPETR/` folder:

```bash
tools/dist_train.sh projects/configs/StreamPETR/stream_petr_r50_704_bs2_seq_428q_nui_60e_mdp.py 8 --work-dir work_dirs/mdp_streampetr
```

The run starts from the dense model, prunes the backbone during the first 930 iterations, and then keeps training for the remaining epochs. The final masks are written to `work_dirs/mdp_streampetr/layer_masks.pkl`.

The pruning settings are in the config's `mdp_prune` dict:

```python
mdp_prune = dict(
    lut_file="ckpts/streampetr_3090_lut_32.pkl",
    prune_ratio=0.45,   # fraction of backbone latency to remove
    imp_start=100,      # start accumulating importance at this iteration
    end_prune=930,      # last pruning step at this iteration
    prune_steps=10,     # number of MINLP pruning steps
    lut_bs=6,           # LUT batch size (1 sample x 6 cameras)
)
```

Configs without `mdp_prune` train exactly as in upstream StreamPETR.

Evaluate with StreamPETR's standard `tools/dist_test.sh` (see its [training/inference guide](https://github.com/exiawsh/StreamPETR/blob/a732df7/docs/training_inference.md)).

## 🙏 Acknowledgements

This code is built on [StreamPETR](https://github.com/exiawsh/StreamPETR) (Apache-2.0). The patch and the MDP config are derived from StreamPETR files.
