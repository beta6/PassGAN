# PassGAN User-Oriented Tuning Guide

This guide explains how to get the best **speed, stability, and password quality** out of PassGAN on your hardware—whether you have a single GPU, multiple GPUs, a high-core CPU, combined CPU+GPU, or several computers on a LAN—without modifying the model definition (`models.py`).

## 1. Quick Start: Inspect Your Hardware

Before tuning, check what PassGAN sees on your machine (CPUs, available RAM, GPUs, and total/free VRAM via `nvidia-smi`):

```bash
python3 -c "import compute; print(compute.detect_hardware())"
```

## 2. Fast Training Optimizations (Why Training Used to Take 10+ Hours)

On a small model/dictionary, most wall time was spent on **overhead**, not math:

- **GPU parameter server (`ps_device="/GPU:0"`, automatic)**: Keeps model weights and Adam slots in VRAM instead of bouncing them across PCIe to `/CPU:0` in `--device multi-gpu` and `--device all` modes (previously the biggest hidden bottleneck!).
- **Zero-copy GPU-resident dataset (automatic for `<= 256 MiB`)**: A 100k-line wordlist is only **~1 MiB** as `uint8`. On GPU runs, PassGAN stores it directly in a non-trainable GPU variable (replicated per GPU tower on multi-GPU, excluded from checkpoints!) and gathers random batches on-device with **zero `feed_dict` and zero PCIe transfers per step**. Opt out with `--no-resident-gpu`.
- **TensorFloat-32 (TF32) & host-pinned DMA (automatic on GPU)**: Enables TF32 execution on Ampere/Ada+ GPUs (e.g., RTX 30xx/40xx) while keeping all weights/checkpoints pure `float32`, and sets `force_gpu_compatible=True` for faster host→device copies. Opt out of TF32 with `--no-tf32` if strict FP32 is required.
- **Colocated backprop & fused gradient packing (automatic)**: Passes `colocate_gradients_with_ops=True` to WGAN-GP penalty and optimizer gradients so backward ops stay on each tower, and packs dense gradients into one contiguous flat buffer per tower before cross-device reduction (opt out with `--no-grad-packing`).
- **Native GPU `NCW` Conv1D (automatic on GPU)**: Eliminates `2 × 44 = 88` unnecessary `tf.transpose` ops per critic step (forward + double-backprop) while keeping CPU towers safe on `NWC` and checkpoint shapes unchanged. Use `--no-fast-conv` only to debug.
- **Live speed diagnostic**: Prints measured `ms/iter`, `iter/s`, and estimated remaining wall time right after warmup (and warns loudly if TensorFlow fell back to CPU-only!).
- **Compiled `make_callable` + async critic steps (automatic)**: Eliminates per-step `feed_dict` hashing across ~2.2M calls and removes `critic_iters - 1` GPU→CPU scalar syncs per iteration.
- **Background batch prefetching + super-batch slicing (automatic)**: Overlaps CPU/NumPy batch preparation with GPU execution using `PrefetchIterator` and contiguous `int32` super-batch slices (disable with `--no-prefetch`).
- **XLA JIT (`--xla`)**: Optional compiler fusion that often accelerates small Conv1D WGAN-GP models on NVIDIA GPUs.
- **Less frequent JSD/JPEG rendering (`--eval-every`, `--plot-every`, `--no-plots`)**: Defaulting to evaluating 10 sample batches + rendering 6 JPEGs every `100` iterations adds up to 2,000 blocking pauses over 200k iterations! Raising `--eval-every 1000 --plot-every 1000 --no-plots` (while keeping `log.pkl`!) removes massive idle time.

```bash
# Fast small-model training on GPU (keeps exact model architecture & WGAN-GP defaults)
python3 train.py \
    -i data/train.txt -o output \
    --device gpu --xla \
    --eval-every 1000 --plot-every 1000 --no-plots \
    --log-file logs/train_fast.log
```

## 3. Automatic Batch Size (`--auto-batch-size`)

Pass `--auto-batch-size` to let PassGAN pick the **largest safe power-of-two batch size** based on your free GPU VRAM and available system RAM (leaving headroom for cuDNN workspaces, optimizer state, and OS page cache):

```bash
# Auto-tuned GPU sampling
python3 sample.py -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device gpu --auto-batch-size -n 10000000 -o gen_passwords.txt

# Auto-tuned training (default stays 64 unless --auto-batch-size is passed)
ipython3 train.py -i data/train.txt -o output \
    --device gpu --auto-batch-size
```

> **Note:** Default training parameters (`--batch-size 64`, `--seq-length 10`, `--layer-dim 128`, `--critic-iters 10`, `--lambda 10.0`, `--learning-rate 1e-4`) are intentionally unchanged so runs stay faithful to the PassGAN paper unless you explicitly override them or enable `--auto-batch-size`.

## 3. Recommended Recipes by Hardware Setup

### A. Single GPU (Fastest for `sample.py`)

For password generation, **GPU-only is faster than CPU+GPU** because per-batch synchronization forces the GPU to wait on the slower CPU tower.

```bash
python3 sample.py \
    -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device gpu --no-gpu-memory-growth \
    --auto-batch-size --flush-every 500 \
    -n 100000000 -o gen_passwords.txt --log-file logs/sample.log
```

**Manual batch-size tuning:** Watch `nvidia-smi -l 1` in another terminal and double `--batch-size` (`1024 → 2048 → 4096 → 8192 → 16384`) until VRAM hits ~85–90% or `pw/s` plateaus. If you hit an OOM error, step back one power of two.

### B. Multi-GPU Workstation

> **Single-GPU-First Recommendation:** For PassGAN's small 1D ResNet (`layer_dim=128`, `seq_length=10–12`), **single GPU (`--device gpu`) consistently beats `--device multi-gpu` in training speed** because cross-GPU PCIe synchronization dominates even with fused gradient packing, colocated gradients, and per-GPU dataset replication. Prefer `--device gpu` for single training runs; use `--device multi-gpu` only with large global batches (`512`–`1024+`) or NVLink, or run **parallel independent jobs** pinned with `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`.

Total `--batch-size` is split across active GPUs, so 2 GPUs generally support ~2× the single-GPU batch size:

```bash
# Multi-GPU sampling
python3 sample.py -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device multi-gpu --auto-batch-size -n 50000000 -o gen_passwords.txt

# Multi-GPU training (test against --device gpu with your batch size to verify speedup)
python3 train.py -i data/train.txt -o output \
    --device multi-gpu --batch-size 1024 --xla \
    --eval-every 1000 --plot-every 1000 --no-plots \
    --gpu-memory-fraction 0.9
```

### C. CPU-Only / Multi-CPU

Split into logical CPU towers while avoiding thread oversubscription (`num_cpus × cpu_threads ≤ physical/logical cores`):

```bash
# Example for an 8-core CPU
python3 train.py -i data/train.txt -o output \
    --device multi-cpu --num-cpus 4 --cpu-threads 2 --inter-op-threads 2 \
    --batch-size 64
```

### D. Combined CPU + GPU (`--device all`)

In `--device all` mode, the default `--cpu-weight 0.25` gives the CPU only `20%` of each batch (`0.25 / (1.0 + 0.25)`).

- **Balanced 1 GPU + 20-thread CPU (~90% cap):**
  ```bash
  python3 train.py -i data/train.txt -o output \
      --device all --num-gpus 1 --num-cpus 1 \
      --cpu-threads 20 --inter-op-threads 4 \
      --gpu-weight 1.0 --cpu-weight 0.9 --gpu-memory-fraction 0.9 \
      --batch-size 256
  ```
- **GPU flat out + complementary 20-thread CPU (recommended when GPU is much faster):**
  ```bash
  python3 train.py -i data/train.txt -o output \
      --device all --num-cpus 1 \
      --cpu-threads 20 --inter-op-threads 4 \
      --gpu-weight 1.0 --cpu-weight 0.15 --no-gpu-memory-growth \
      --batch-size 256
  ```

Watch the startup line `[compute] mode=all ...` and `Tower batch split: [...]`. If GPU utilization drops in `nvidia-smi` between steps, lower `--cpu-weight` (e.g. `0.15 → 0.1`) or switch to `--device gpu` / `multi-gpu`.

## 4. Multi-Computer LAN Coordination Without Bottlenecks

Use a **shared token** (`PASSGAN_LAN_TOKEN`) on a trusted LAN.

### LAN Sampling (Adaptive Shards Prevent Stragglers)

Add `--lan-adaptive-shards` on the coordinator so fast GPU workers automatically receive **larger shards** (up to 4×) and slow CPU workers receive **smaller shards** (down to 0.25×), preventing a slow machine from holding the last shard at the end of a job:

```bash
# Coordinator
export PASSGAN_LAN_TOKEN="your-shared-secret"
python3 sample.py \
    -i pretrained -c pretrained/checkpoints/195000.ckpt \
    -o gen_passwords.txt -n 100000000 --device gpu --auto-batch-size \
    --lan-coordinator --lan-host 0.0.0.0 --lan-port 8765 \
    --lan-shard-size 65536 --lan-adaptive-shards \
    --lan-lease-seconds 300 --log-file logs/lan_sample.log

# Each LAN worker (CPU, GPU, multi-GPU, or CPU+GPU)
export PASSGAN_LAN_TOKEN="your-shared-secret"
python3 cluster.py worker \
    --task sample --coordinator http://COORDINATOR_IP:8765 \
    -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device gpu --auto-batch-size --log-file logs/worker.log
```

### LAN Training (Slower Links & Mixed Hardware)

- Pass `--lan-compress` on slow Wi-Fi / 100 Mbps links to zlib-compress weight and gradient binary frames (leave off on fast 1 Gbps+ wired LAN for lower CPU overhead).
- Workers do **not** need the raw wordlist file.
- Use `--no-lan-include-local` on the coordinator if it is a weak control box.

```bash
# Coordinator
export PASSGAN_LAN_TOKEN="your-shared-secret"
python3 train.py \
    -i data/train.txt -o output --storage auto \
    --device gpu --auto-batch-size \
    --lan-coordinator --lan-host 0.0.0.0 --lan-port 8765 \
    --lan-min-workers 2 --lan-compress --log-file logs/lan_train.log

# Each LAN worker
export PASSGAN_LAN_TOKEN="your-shared-secret"
python3 cluster.py worker \
    --task train --coordinator http://COORDINATOR_IP:8765 \
    --device all --log-file logs/train_worker.log
```

## 5. Saving & Resuming Long Runs (`run_params.txt`)

Every `train.py` run automatically saves its effective execution parameters to **`<output-dir>/run_params.txt`**, alongside `training_state.json`, checkpoints, `log.pkl`, character maps, and `.cache/dataset.mmap`.

```bash
# Resume cleanly using saved run_params.txt and cached dataset (even if raw data moved)
python3 train.py -o output --resume

# Resume and extend target iterations (explicit CLI flags override run_params.txt)
python3 train.py -o output --resume --iters 400000

# Resume from a specific checkpoint
python3 train.py -o output --resume-from output/checkpoints/checkpoint_50000.ckpt
```

Pressing `Ctrl+C` saves an emergency checkpoint, updates `training_state.json`, and flushes `log.pkl` so progress is preserved.

## 6. Low-RAM Tuning for Multi-GB Dictionaries

| Dataset Size | Recommended Options |
| --- | --- |
| `< 100 MiB` | `--storage auto` (uses compact `uint8` RAM array, ~10 bytes/password) |
| `100 MiB – 5 GiB` | `--storage auto --jsd-sample-size 200000` |
| `> 5 GiB` (e.g., Rocktastic) | `--storage disk --cache-dir /fast-ssd/passgan_cache --chunk-size 65536 --jsd-sample-size 100000` |

Put `--cache-dir` on an **NVMe/SSD** rather than a spinning HDD or a small `/tmp` partition.

## 7. Model Quality & WGAN-GP Convergence Tips

Speed isn't everything—keep an eye on generation quality:

- **Monitor JSD (`js1`–`js4`) and `disc_cost`** in the live console or `log.pkl`. Lower JSD means generated passwords better match the real character n-gram distribution.
- **Large `--batch-size` caveat**: Very large training batches (e.g., `512+`) speed up iterations on big GPUs, but can smooth gradients too much and slow WGAN-GP convergence per epoch. Compare JSD curves against the default `--batch-size 64`.
- **Keep `--seq-length` matched** between `data/clean.py`, `train.py`, and `sample.py`.
- **Filter dirty inputs first** with `data/clean.py raw.txt data/train.txt --max-length 10` to avoid wasting vocabulary slots on rare control bytes.
- **Do not over-tune `--learning-rate` or `--lambda`**: Start with defaults (`1e-4`, `10.0`, `--critic-iters 10`). Lower `--learning-rate` (e.g., `5e-5`) only if you see non-finite critic cost warnings.

## 8. Quick Troubleshooting

| Symptom | Fix |
| --- | --- |
| `OOM` on GPU | Remove `--auto-batch-size` and halve `--batch-size`, or add `--gpu-memory-fraction 0.85` |
| GPU waits at low % in `--device all` | Lower `--cpu-weight` (`0.15` → `0.1`) or use `--device gpu` / `multi-gpu` |
| `sample.py` feels slow on GPU | Use `--device gpu` (not `all`) and raise `--batch-size` with `--flush-every 500` |
| High RAM usage when loading wordlist | Pass `--storage disk --jsd-sample-size 100000` |
| LAN worker finishes much slower than others | Enable `--lan-adaptive-shards` on sampling coordinator; check `--lan-compress` on Wi-Fi |
| `multi-gpu` slower than `gpu` | Expected on small Conv1D models without NVLink. Use `--device gpu` (fastest), raise `--batch-size` (`512`–`1024+`), or run independent jobs per GPU via `CUDA_VISIBLE_DEVICES=0/1` |
| Want strict FP32 or unpacked grad reduction | Pass `--no-tf32` (disables TF32 on Ampere/Ada+) or `--no-grad-packing` (disables fused flat-buffer gradient packing) |
| Want to double-check what a run used | Open `<output-dir>/run_params.txt` or `<output-dir>/training_state.json` |

## 9. 20 Optimized & Commented Command-Line Examples

Every example below uses verified flags from `train.py`, `sample.py`, `cluster.py`, and `data/clean.py`, keeping `models.py` unchanged.

### 1. RTX 4060 (8 GB VRAM) — Fast Training on a 100k Wordlist
```bash
# 100k lines (~1 MiB as uint8) stays GPU-resident with zero PCIe copies per step.
# --xla fuses small Conv1D ops; --eval-every 1000/--no-plots cuts blocking overhead.
# 50k iters ≈ 320 epochs at batch 64 (resume later with --iters 100000 if JSD is still falling).
python3 train.py \
    -i data/train_100k.txt -o out_4060_100k \
    --device gpu --no-gpu-memory-growth --xla \
    --storage memory --batch-size 64 \
    --eval-every 1000 --plot-every 1000 --no-plots \
    --save-every 5000 --iters 50000 \
    --log-file logs/train_4060_100k.log
```

### 2. Mid-Range GPU (6–8 GB VRAM) — RockYou (~14M Lines, Paper Defaults)
```bash
# Classic paper hyperparameters (batch 64, lr 1e-4, critic 10, lambda 10.0, 200k iters).
# --storage auto uses compact uint8 RAM (~140 MiB) or switches to disk if RAM is tight.
python3 train.py \
    -i data/rockyou-train.txt -o out_rockyou \
    --device gpu --no-gpu-memory-growth \
    --storage auto --jsd-sample-size 200000 \
    --batch-size 64 --iters 200000 --save-every 5000 \
    --eval-every 1000 --plot-every 1000 --no-plots \
    --log-file logs/train_rockyou.log
```

### 3. High-End GPU (24 GB VRAM, RTX 3090/4090) — Fast Large-Batch Training
```bash
# Uses larger batch (256) + XLA for high SM saturation while keeping VRAM healthy.
# Compare js1-js4 in log.pkl against batch 64 to confirm convergence quality.
python3 train.py \
    -i data/rockyou-train.txt -o out_4090 \
    --device gpu --no-gpu-memory-growth --xla \
    --storage memory --batch-size 256 \
    --eval-every 1000 --plot-every 1000 --no-plots \
    --save-every 5000 --iters 100000 \
    --log-file logs/train_4090.log
```

### 4. Budget / Laptop GPU (4 GB VRAM) — Safe Low-VRAM Training
```bash
# Caps VRAM at 80% and avoids holding the dataset tensor in VRAM to prevent OOM.
# Ideal when sharing a laptop GPU with a desktop compositor.
python3 train.py \
    -i data/train.txt -o out_laptop_gpu \
    --device gpu --gpu-memory-fraction 0.8 --no-resident-gpu \
    --batch-size 64 --iters 100000 --save-every 5000 \
    --eval-every 1000 --plot-every 1000 --no-plots \
    --log-file logs/train_laptop.log
```

### 5. Multi-GPU Server (2×–4× GPUs) — Large-Batch Training (Compare vs `--device gpu`)
```bash
# Uses fused flat-buffer gradient packing, colocated backprop, TF32, and per-GPU dataset cache.
# Note: on small models without NVLink, --device gpu is often faster—always benchmark ms/iter!
# Pass --no-grad-packing or --no-tf32 only to debug numerical/placement issues.
python3 train.py \
    -i data/big_train.txt -o out_multigpu \
    --device multi-gpu --no-gpu-memory-growth --xla \
    --batch-size 1024 --storage auto \
    --eval-every 1000 --plot-every 1000 --no-plots \
    --save-every 5000 --iters 200000 \
    --log-file logs/train_multigpu.log
```

### 6. Multi-CPU Workstation (16 Cores, No GPU) — Balanced CPU Training
```bash
# 4 logical CPU towers × 4 intra-op threads = 16 cores (avoids thread oversubscription).
# Lower --iters first to benchmark measured ms/iter printed after iteration 6.
python3 train.py \
    -i data/train.txt -o out_multicpu \
    --device multi-cpu --num-cpus 4 --cpu-threads 4 --inter-op-threads 4 \
    --storage auto --batch-size 64 \
    --eval-every 500 --plot-every 500 --no-plots \
    --iters 50000 --save-every 5000 \
    --log-file logs/train_multicpu.log
```

### 7. Combined 1 GPU + 20-Thread CPU (~90% Balanced Share)
```bash
# Default --cpu-weight 0.25 gives CPU only 20% of each batch.
# Raising --cpu-weight to 0.9 balances a strong 20-thread CPU alongside 1 GPU.
python3 train.py \
    -i data/train.txt -o out_gpu_cpu_90 \
    --device all --num-gpus 1 --num-cpus 1 \
    --cpu-threads 20 --inter-op-threads 4 \
    --gpu-weight 1.0 --cpu-weight 0.9 --gpu-memory-fraction 0.9 \
    --batch-size 256 --eval-every 1000 --plot-every 1000 --no-plots \
    --log-file logs/train_all_90.log
```

### 8. Fast GPU + Complementary 20-Thread CPU (No GPU Stall)
```bash
# Keeps the GPU running flat out with full VRAM while CPU contributes a small 0.15 share.
# Drop --cpu-weight to 0.1 or switch to --device gpu if nvidia-smi shows GPU dips.
python3 train.py \
    -i data/train.txt -o out_gpu_cpu_comp \
    --device all --num-cpus 1 \
    --cpu-threads 20 --inter-op-threads 4 \
    --gpu-weight 1.0 --cpu-weight 0.15 --no-gpu-memory-growth \
    --batch-size 256 --eval-every 1000 --plot-every 1000 --no-plots \
    --log-file logs/train_all_comp.log
```

### 9. Huge Dictionary (10+ GB / 1B Lines, e.g. Rocktastic) on 8–16 GB RAM
```bash
# Disk-backed memmap keeps Python RAM flat using sequential shuffled chunks (~640 KiB each).
# Put --cache-dir on an NVMe/SSD (not a small /tmp or spinning HDD).
python3 train.py \
    -i /data/rocktastic_clean.txt -o out_rocktastic \
    --storage disk --cache-dir /fast-ssd/passgan_cache \
    --chunk-size 65536 --jsd-sample-size 100000 \
    --device gpu --no-gpu-memory-growth --xla \
    --batch-size 128 --eval-every 2000 --plot-every 2000 --no-plots \
    --save-every 5000 --iters 200000 \
    --log-file logs/train_rocktastic.log
```

### 10. Longer Custom Passwords (12–16 Chars / Passphrases)
```bash
# Step A: Clean wordlist keeping spaces up to 16 chars.
python3 data/clean.py raw_phrases.txt data/phrases_16.txt \
    --max-length 16 --allow-spaces --log-file logs/clean_16.log

# Step B: Train with matching --seq-length 16 (uses more VRAM, so keep batch moderate or auto).
python3 train.py \
    -i data/phrases_16.txt -o out_len16 \
    --seq-length 16 --device gpu --auto-batch-size --xla \
    --eval-every 1000 --plot-every 1000 --no-plots \
    --save-every 5000 --iters 150000 \
    --log-file logs/train_len16.log
```

### 11. Legacy Non-UTF-8 Wordlist (Latin-1 Encoded Leak)
```bash
# Avoids replacement chars on raw Latin-1 leaks and caps vocabulary to keep uint8/compact tensors.
python3 train.py \
    -i data/legacy_leak.txt -o out_latin1 \
    --encoding latin-1 --max-vocab-size 256 \
    --device gpu --xla --storage auto \
    --batch-size 64 --eval-every 1000 --plot-every 1000 --no-plots \
    --log-file logs/train_latin1.log
```

### 12. Resume an Interrupted Run Automatically (`run_params.txt`)
```bash
# Reloads all saved parameters from out_rockyou/run_params.txt and reuses .cache/dataset.mmap.
# Works even if the original raw wordlist was moved or deleted!
python3 train.py -o out_rockyou --resume --log-file logs/resume_rockyou.log
```

### 13. Resume from a Specific Checkpoint & Extend Iterations
```bash
# Explicit CLI flags override run_params.txt while preserving seq_length, layer_dim, lr, etc.
# Useful when JSD is still dropping at 50k and you want to continue to 150k.
python3 train.py \
    -o out_4060_100k \
    --resume-from out_4060_100k/checkpoints/checkpoint_50000.ckpt \
    --iters 150000 --log-file logs/extend_100k.log
```

### 14. Pretrained RockYou (`pretrained`, 10 Chars) — Max-Speed Single-GPU Sampling
```bash
# GPU-only is faster than --device all for sample.py (avoids CPU tower sync).
# --auto-batch-size picks the largest safe power-of-two batch for your free VRAM.
python3 sample.py \
    -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device gpu --no-gpu-memory-growth --auto-batch-size \
    --flush-every 500 -n 10000000 -o gen_rockyou_10m.txt \
    --log-file logs/sample_rockyou.log
```

### 15. Pretrained `commonu11` (11 Chars) — 10M Candidates
```bash
# Always pass --seq-length 11 to match commonu11's training sequence length.
python3 sample.py \
    -i commonu11 -c commonu11/checkpoints/checkpoint_195000.ckpt \
    --seq-length 11 --device gpu --no-gpu-memory-growth \
    --batch-size 8192 --flush-every 500 \
    -n 10000000 -o gen_commonu11_10m.txt \
    --log-file logs/sample_commonu11.log
```

### 16. Pretrained `csho10` (10 Chars) — 100M Candidates (Append + Bounded RAM)
```bash
# Smaller --flush-every (250) caps RAM buffer while writing 100M lines cleanly.
# Pass --append only when intentionally adding to an existing candidate file.
python3 sample.py \
    -i csho10 -c csho10/checkpoints/checkpoint_150000.ckpt \
    --device gpu --no-gpu-memory-growth \
    --batch-size 4096 --flush-every 250 \
    -n 100000000 -o gen_csho10_100m.txt \
    --log-file logs/sample_csho10.log
```

### 17. Deterministic Reproducible Benchmark Sampling (CI / Scripts)
```bash
# Fixed --seed, plain uncolored output (--no-color), and live logfile for repeatable comparisons.
python3 sample.py \
    -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device gpu --batch-size 1024 --seed 42 \
    -n 50000 -o bench_samples.txt \
    --no-color --log-file logs/bench.log
```

### 18. Pre-Clean a Raw Multi-GB Wordlist Before Training
```bash
# Fast ASCII filtering strips non-printable control bytes, CRLF, and lines > 10 chars.
# Refuses to overwrite the input file (including via symlinks) and prints kept/skipped counts.
python3 data/clean.py \
    /data/raw_dump.txt /data/clean_10.txt \
    --max-length 10 --log-file logs/clean_dump.log
```

### 19. Multi-Computer LAN Sampling Cluster (Adaptive Shards)
```bash
# Coordinator: --lan-adaptive-shards scales shard sizes dynamically to each worker's pw/s speed,
# preventing slow CPU nodes from holding a large straggler shard at the end.
export PASSGAN_LAN_TOKEN="change-this-shared-secret"
python3 sample.py \
    -i pretrained -c pretrained/checkpoints/195000.ckpt \
    -o gen_lan_100m.txt -n 100000000 \
    --device gpu --auto-batch-size \
    --lan-coordinator --lan-host 0.0.0.0 --lan-port 8765 \
    --lan-shard-size 65536 --lan-adaptive-shards --lan-lease-seconds 300 \
    --log-file logs/lan_sample_coord.log

# On each additional LAN computer (use --device gpu for GPU boxes, --device all for CPU+GPU):
export PASSGAN_LAN_TOKEN="change-this-shared-secret"
python3 cluster.py worker \
    --task sample --coordinator http://192.168.1.10:8765 \
    -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device gpu --auto-batch-size \
    --log-file logs/lan_sample_worker.log
```

### 20. Multi-Computer LAN Training Cluster (Compressed Links)
```bash
# Coordinator: holds authoritative model, dataset, JSD logs, and checkpoints.
# --lan-compress zlib-compresses weight/gradient frames (helpful on Wi-Fi / 100 Mbps LAN).
export PASSGAN_LAN_TOKEN="change-this-shared-secret"
python3 train.py \
    -i data/train.txt -o out_lan_train \
    --storage auto --device gpu --no-gpu-memory-growth \
    --batch-size 64 --eval-every 1000 --plot-every 1000 --no-plots \
    --lan-coordinator --lan-host 0.0.0.0 --lan-port 8765 \
    --lan-min-workers 2 --lan-compress \
    --log-file logs/lan_train_coord.log

# On each LAN worker (workers do NOT need the raw wordlist file):
export PASSGAN_LAN_TOKEN="change-this-shared-secret"
python3 cluster.py worker \
    --task train --coordinator http://192.168.1.10:8765 \
    --device gpu --log-file logs/lan_train_worker.log
```
