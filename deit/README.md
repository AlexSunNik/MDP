# MDP: Multi-Dimensional Pruning for DeiT

This folder contains the implementation of **Multi-Dimensional Pruning (MDP)** for the DeiT-Base vision transformer on ImageNet (Table 2 of the paper).

MDP jointly prunes, in every transformer block, the **embedding dimension**, the **number of heads**, the **query/key dimension**, the **value dimension** and the **MLP hidden dimension**. The choice of dimensions is posed as a Mixed-Integer Nonlinear Program (MINLP) whose latency constraint comes from per-block latency lookup tables (LUTs).

## 📊 Results (DeiT-Base, ImageNet)

Speed is measured on an NVIDIA V100 with batch size 256. Speedup is relative to dense DeiT-Base.

| Model | `LATENCY_TARGET` | Top-1 (%) | Speedup |
|---|---|---|---|
| DeiT-B (dense) | – | 83.36 | 1.00× |
| MDP-54% | 0.54 | 83.47 | 1.87× |
| MDP-50% | 0.50 | 83.29 | 2.03× |
| MDP-39% | 0.39 | 82.65 | 2.73× |
| MDP-19% | 0.19 | 78.21 | 5.57× |

## 🚀 Setup

### 1. Environment

```bash
pip install -r requirements.txt
```

**MINLP solver.** The MINLP is solved with Pyomo's MindtPy, using GLPK for the MILP subproblems and IPOPT for the NLP subproblems:

```bash
apt install -y glpk-utils libglpk-dev
conda install -c conda-forge ipopt
```

> 💡 To check the solver setup, run the [Pyomo MindtPy example](https://pyomo.readthedocs.io/en/6.8.0/contributed_packages/mindtpy.html).

**Mixed precision (optional).** The paper runs used [NVIDIA APEX](https://github.com/NVIDIA/apex#quick-start). If APEX is installed, `prune.py --amp` uses APEX AMP; otherwise it falls back to native PyTorch AMP. Install APEX to match the original setup exactly.

### 2. Data and assets

- **ImageNet-1K**: download [ImageNet](https://image-net.org/download.php) and arrange it in the standard `train/` and `val/` folder layout.
- **Pretrained DeiT-Base (distilled)** and the **RegNetY-160 teacher** are downloaded automatically from the official DeiT release (`--pretrained`, `--teacher-path`).
- **Latency LUTs** ship with this repo in [`luts/`](luts):

| File | Used for |
|---|---|
| `{mlp,qk,vandproj}_lut_BS256_NUM_TOKENS198_v100.pkl` | Latency LUTs (V100, batch 256) for the MINLP (`--lut_type latency`, the default) |
| `FLOPs_{mlp,qk,vandproj}_lut_BS576_NUM_TOKENS198_v100.pkl` | FLOPs LUTs for FLOPs-constrained pruning (`--lut_type flops`) |
| `latency_head.json` | Per-block latency table inherited from NViT (`--latency_look_up_table`) |

## 🏃‍♂️ Running MDP

There are three steps: **prune**, then **finetune**, then **evaluate**. Each script takes its paths from environment variables.

### Step 1: Prune

```bash
DATA_PATH=/path/to/imagenet OUTPUT_DIR=./results LATENCY_TARGET=0.54 bash scripts/prune.sh
```

- `LATENCY_TARGET` is the fraction of dense-model latency to keep: `0.54`, `0.50`, `0.39` or `0.19` for the rows of the table above.
- The script prunes over 80 MINLP steps, one every 200 iterations, then exits (`--pruning_exit`). The default is 4 GPUs (`NGPUS`).
- Output: `${OUTPUT_DIR}/global_prune_IMNET_deit_base_distilled_patch16_224_lr1e-05_80x200_lr1e-5_Global_39000_lat_0.0005_target_<T>_ft_50/pruned_checkpoint.pth`

To prune under a FLOPs budget instead of a latency budget, set `LUT_TYPE=flops`.

### Step 2: Finetune

```bash
DATA_PATH=/path/to/imagenet PRUNED_DIR=<output directory of step 1> bash scripts/finetune.sh
```

- The script finetunes for 300 epochs (`EPOCHS`) with hard distillation from RegNetY-160, as in DeiT. The default is 8 GPUs (`NGPUS`).
- Output: `${PRUNED_DIR}/ft_dense_300_lr_0.0002_a_0.5_T_20.0/ft_checkpoint.pth`

### Step 3: Evaluate

```bash
DATA_PATH=/path/to/imagenet CKPT=<path to ft_checkpoint.pth> bash scripts/eval.sh
```

### Measuring speed

`benchmark_speed.py` measures the throughput of a pruned checkpoint against dense DeiT-Base. `benchmark_speed_trt.py` does the same with Torch-TensorRT. Both take `--finetune <checkpoint>`.

## 🛠️ Building your own LUTs

The LUTs in `luts/` were profiled on a V100. To target other hardware, regenerate them on that GPU:

```bash
python tools/build_latency_lut.py --lut-name qk       --batch-size 256 --output-dir my_luts
python tools/build_latency_lut.py --lut-name vandproj --batch-size 256 --output-dir my_luts
python tools/build_latency_lut.py --lut-name mlp      --batch-size 256 --output-dir my_luts
```

Then pass `--lut_dir my_luts` to `prune.py`. The engine looks for files named `*_BS256_*` for latency LUTs, so profile at batch size 256 or change `BS` in `pruning_core/pruning_engine.py` to match. `tools/build_flops_lut.py` works the same way for the FLOPs LUTs.

## 📁 Code structure

```
deit/
├── prune.py                  # Step 1: MDP pruning (MINLP every --interval_prune iterations)
├── finetune.py               # Step 2: finetune the pruned model with distillation
├── eval.py                   # Step 3: ImageNet evaluation of a pruned checkpoint
├── benchmark_speed*.py       # throughput measurement (PyTorch / Torch-TensorRT)
├── model_pruning.py          # defines the prunable dimensions of the ViT (EMB/HEAD/QK/V/MLP)
├── pruning_core/
│   ├── pruning_engine.py     # MDP pruning engine: importance scores + MINLP formulation and solve
│   ├── pruning_utils.py      # engine construction and helpers
│   └── pruning_helper.py
├── configs/mdp_deit.json     # pruning engine config
├── luts/                     # latency / FLOPs lookup tables
├── tools/                    # LUT builders
└── scripts/                  # prune / finetune / eval launch scripts
```

## 🙏 Acknowledgements

This code builds on [DeiT](https://github.com/facebookresearch/deit) and [NViT](https://github.com/NVlabs/NViT).
