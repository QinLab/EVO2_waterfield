
(evo2) [hqin@wf-a3-highgpu-1g-1 ~]$ 
(evo2) [hqin@wf-a3-highgpu-1g-1 ~]$ cat Evo2-waterfield-installation.MD 
# Evo2 Waterfield Installation

Validated on Waterfield (Hopper node) on **March 5, 2026**.

## Scope

This guide installs a **full Evo2 stack** for:

- `evo2_7b`
- `evo2_1b_base`
- `evo2_20b`

`evo2_40b` needs multi-GPU Hopper access (typically 8 GPUs) and is deferred.

## Key Rules

- Use `python=3.11` for `transformer-engine-torch=2.3.0` compatibility.
- Keep `pytorch` and `transformer-engine-torch` in **conda/mamba** (do not mix pip torch with conda TE).
- On compute nodes, run:
  - `source ~/miniforge3/etc/profile.d/conda.sh`
  - before `conda activate evo2`.
- For FlashAttention, prefer a prebuilt wheel URL to avoid cross-filesystem wheel move errors.

## 1) Get a GPU allocation

Example (1x H100):

```bash
salloc -p h100flex-1 --gres=gpu:1 -c 16 -t 04:00:00
```

If memory flags fail (`Requested node configuration is not available`), remove `--mem` and retry.

## 2) Create and activate environment

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda create -n evo2 python=3.11 -y
conda activate evo2
pip install -U pip setuptools wheel
```

## 3) Install CUDA build tools

```bash
conda install -c nvidia cuda-nvcc cuda-cudart-dev -y
```

## 4) Install PyTorch + Transformer Engine (conda)

Preferred with `mamba`:

```bash
mamba install -c conda-forge pytorch=2.7.1 transformer-engine-torch=2.3.0 -y
```

Fallback:

```bash
conda install -c conda-forge pytorch=2.7.1 transformer-engine-torch=2.3.0 -y
```

## 5) Install FlashAttention (supported Evo2 range)

Install helper build deps:

```bash
pip install psutil ninja cmake
```

Install prebuilt FlashAttention wheel (recommended):

```bash
pip install --no-cache-dir \
"https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
```

## 6) Install Evo2

```bash
pip install evo2
```

## 7) Verify installation

```bash
python -c "import torch, flash_attn; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'flash-attn', flash_attn.__version__)"
python -m evo2.test.test_evo2_generation --model_name evo2_7b
```

Expected: test completes and reports score match near expected baseline (`~89.25%`).

## 8) Validate larger checkpoints

```bash
python -m evo2.test.test_evo2_generation --model_name evo2_1b_base
python -m evo2.test.test_evo2_generation --model_name evo2_20b
```

## 9) Reproducibility snapshot

```bash
conda env export -n evo2 > evo2_env_2026-03-05.yml
pip freeze > evo2_pip_2026-03-05.txt
```

## Troubleshooting

### `CondaError: Run 'conda init' before 'conda activate'`

Use:

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate evo2
```

### FlashAttention build error: `Invalid cross-device link`

Cause: pip wheel move across filesystems.  
Fix: install prebuilt wheel URL (Section 5).

### FlashAttention warning about unsupported version

Evo2 reports supported flash-attn range `>=2.1.1, <=2.7.4.post1`.  
Pin to `2.7.4.post1` unless you intentionally test newer versions.

### Mixed pip/conda torch stack issues

If `torch` was installed with pip while TE came from conda, remove pip torch/triton and reinstall conda `pytorch + transformer-engine-torch` together.
(evo2) [hqin@wf-a3-highgpu-1g-1 ~]$ 

