# PassGAN

Implementation of [_PassGAN: A Deep Learning Approach for Password Guessing_](https://arxiv.org/abs/1709.00440), built on the WGAN-GP architecture from [_Improved Training of Wasserstein GANs_](https://arxiv.org/abs/1704.00028) and [improved_wgan_training](https://github.com/igul222/improved_wgan_training).

This repository includes three pretrained models:

- `pretrained`: Original RockYou model (10-character sequences, checkpoint `195000.ckpt`)
- `commonu11`: `darkc0de + openwall + xato-net-10M` filtered/unique model (11-character sequences, checkpoint `checkpoint_195000.ckpt`)
- `csho10`: `crackstation-only-human` model (10-character sequences, checkpoint `checkpoint_150000.ckpt`)

## What Was Modernized and Improved

- **Modern Python & Dependencies (`requirements.txt`)**: Replaced the obsolete Python 3.9 / TensorFlow 2.5.1 / NumPy 1.19.5 freeze with clean direct dependencies targeting **Python 3.11+** (tested on Python 3.13): `tensorflow>=2.20.0,<3.0.0`, `numpy>=2.1.0,<3.0.0`, and `matplotlib>=3.9.0,<4.0.0`.
- **Legacy Checkpoint Compatibility**: Retains `tf.compat.v1` variable names and graph structure so all included pretrained checkpoints load without conversion.
- **Python 3 & TensorFlow 2 Fixes**:
  - Replaced removed `xrange` with `range` in `tflib/ops/conv1d.py`.
  - Replaced removed `tf.pack` / `tf.unpack` with `tf.concat` in `tflib/ops/linear.py`.
  - Replaced deprecated `reduction_indices` with `axis` and `tf.random_normal` / `tf.random_uniform` with `tf.random.normal` / `tf.random.uniform`.
  - Updated `Conv1D` to transpose `NCW <-> NWC` around `tf.nn.conv1d(..., data_format="NWC")` and add biases via broadcasting, avoiding CPU `UnimplementedError` and the old `tf.squeeze()` bug when batch size or sequence length is `1`.
  - Added fallback `encoding="latin1"` loading in `utils.load_charmaps()` so Python 2 pickles (such as `pretrained/charmap.pickle`) load cleanly on Python 3.
  - Made `tensorflow` and `matplotlib` imports lazy so pure-Python utilities, CLI validation, and unit tests run without heavy dependencies.
  - Removed the import-time `locale.setlocale(locale.LC_ALL, "")` side effect in `tflib/__init__.py`.
- **Defensive Programming & Reliability**:
  - Strict CLI argument validation across `sample.py`, `train.py`, and `data/clean.py` (positive counts/dimensions, finite hyperparameters, missing/mismatched checkpoint `.meta`/`.index` files, output directory vs file checks, identical input/output protection).
  - Exact sample count generation in `sample.py` (no longer drops remainder when `--num-samples` is not divisible by `--batch-size`). Overwrite is now the default; pass `--append` to append.
  - Streaming line-by-line dataset loading with context managers, CRLF stripping, configurable encoding/error handling, no hardcoded `data/tempshf.txt` write, and atomic pickle writes for character maps and `log.pkl`.
  - **Low-RAM training (`utils.py`, `train.py`)**: Two-pass streaming encoder (`EncodedDataset` / `prepare_training_dataset`) packs passwords as `uint8`/`uint16` arrays or disk-backed `.mmap` chunks (`--storage auto|memory|disk`), uses `int32` index permutations when `N < 2³¹`, stores only n-gram count tables in `NgramLanguageModel` (no raw sample tuple copies), and bounds JSD evaluation via Algorithm R reservoir sampling (`--jsd-sample-size`).
  - Guarded against division-by-zero and empty-model edge cases in `utils.NgramLanguageModel`, NaN gradients in WGAN-GP (`+ 1e-12` inside `sqrt`), non-finite critic cost warnings, circular parameter aliases, and infinite loops when dataset size `< batch_size`.
  - Moved `tf.train.Saver()` outside the training loop to avoid graph growth/memory leaks, added graceful `KeyboardInterrupt` log flushing, and saved a final checkpoint when training finishes.
  - Rewritten `data/clean.py` with `argparse`, configurable `--max-length` and `--allow-spaces`, fast ASCII decoding, and kept/skipped statistics.
- **Unit Tests**: Added `tests/test_passgan.py`, `tests/test_compute.py`, `tests/test_distributed.py`, `tests/test_console.py`, `tests/test_memory.py`, `tests/test_edge_cases.py`, `tests/test_resume.py`, `tests/test_autotune_and_params.py`, and `tests/test_speed_opts.py` (**86 tests total**).
- **Colorful Console Status & Logfile Support (`console.py`)**: Thread-safe, timestamped, color-coded progress reporting (`TASK`, `INFO`, `PROG` with %, rate & ETA, `OK`, `WARN`, `ERROR`, `DEBUG`) across `sample.py`, `train.py`, `cluster.py`, `data/clean.py`, `utils.py`, `compute.py`, `distributed.py`, and `tflib/plot.py`, with `--log-file` (plain-text, ANSI-stripped, live-flushed), `--no-color` / `NO_COLOR`, and `--verbose`.
- **Multi-Device & Multi-Computer LAN Acceleration (No Model Changes)**:
  - `compute.py`: Modular hardware detection, RAM budget warnings, GPU memory growth/fraction control, CPU thread tuning, weighted batch splitting, and multi-tower TF v1 graph builders preserving exact `models.py` variable names for `--device auto|cpu|gpu|multi-cpu|multi-gpu|all`.
  - `distributed.py`: Zero-pickle, length-prefixed binary tensor serialization (`pack_arrays` / `unpack_arrays` with dtype/shape/finiteness checks and optional zlib compression), optional constant-time Bearer token auth, fault-tolerant lease-based `ShardQueue` for LAN sampling, and exact weighted synchronous `GradientAggregator` for LAN training.
  - `cluster.py`: CLI worker launcher connecting CPU, GPU, multi-GPU, multi-CPU, or CPU+GPU machines across a LAN to either a sampling or training coordinator.

## Getting Started

### Requirements

- Python **3.11+** (tested with Python 3.13)
- Recommended: a virtual environment

### Option 1: Virtual Environment (`venv`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Option 2: Conda (with CUDA/cuDNN)

```bash
conda create --name tf python=3.11
conda activate tf
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** `cudatoolkit=11.2` and `cudnn=8.1.0` target older TensorFlow CUDA 11 builds (e.g. TF 2.10/2.11). TensorFlow `>=2.20.0` in `requirements.txt` bundles or uses newer CUDA 12 libraries (via `pip install "tensorflow[and-cuda]"` on Linux); adjust your CUDA/cuDNN versions if TensorFlow does not detect your GPU.

For CPU-only environments, you may install `tensorflow-cpu>=2.20.0,<3.0.0` instead of `tensorflow`.

> **Note:** Checkpoints and `charmap.pickle` / `inv_charmap.pickle` use Python `pickle`. Only load model artifacts from trusted sources.

## Usage

### Generating Password Samples (`sample.py`)

By default, `sample.py` overwrites `--output` and writes the **exact** number of requested passwords (`--num-samples`). Pass `--append` to append to an existing file, and `--seed` for reproducible output.

#### 1. RockYou (`pretrained`, 10 chars)

```bash
python3 sample.py \
    --input-dir pretrained \
    --checkpoint pretrained/checkpoints/195000.ckpt \
    --output gen_passwords.txt \
    --batch-size 1024 \
    --num-samples 1000000
```

#### 2. `commonu11` (11 chars)

`--seq-length` must match the training sequence length (`11` for `commonu11`):

```bash
python3 sample.py \
    --input-dir commonu11 \
    --checkpoint commonu11/checkpoints/checkpoint_195000.ckpt \
    --output gen_passwords.txt \
    --seq-length 11 \
    --batch-size 1024 \
    --num-samples 10000000
```

#### 3. `csho10` (10 chars)

```bash
python3 sample.py \
    --input-dir csho10 \
    --checkpoint csho10/checkpoints/checkpoint_150000.ckpt \
    --output gen_passwords.txt \
    --batch-size 1024 \
    --num-samples 100000000
```

#### Additional `sample.py` options

- `--append`: Append to `--output` instead of overwriting it.
- `--flush-every N`: Flush buffered passwords to disk every `N` batches (default: `1000`).
- `--seed N`: Set NumPy and TensorFlow random seeds for reproducible sampling.

> For improved cracking coverage, merge and deduplicate generated lists with the original wordlist.

### Cleaning Wordlists (`data/clean.py`)

Filter a raw wordlist to printable ASCII lines within a maximum length before training:

```bash
python3 data/clean.py raw_wordlist.txt data/train.txt --max-length 10
```

Pass `--allow-spaces` to retain passwords containing ASCII spaces.

### Training Your Own Model (`train.py`)

Training on a large dataset (100 MB+) typically takes several hours on a modern GPU.

```bash
# Download the RockYou training split (80%, <= 10 chars)
curl -L -o data/train.txt \
    https://github.com/brannondorsey/PassGAN/releases/download/data/rockyou-train.txt

# Train for 200,000 iterations, saving checkpoints every 5,000
python3 train.py \
    --output-dir output \
    --training-data data/train.txt
```

#### Useful `train.py` options

| Flag | Default | Description |
| --- | --- | --- |
| `--training-data`, `-i` | `data/train.txt` | Input wordlist (one password per line) |
| `--output-dir`, `-o` | *(required)* | Output directory for checkpoints, samples, maps, and logs |
| `--save-every`, `-s` | `5000` | Save checkpoint every N iterations (plus final checkpoint) |
| `--iters`, `-n` | `200000` | Total training iterations |
| `--batch-size`, `-b` | `64` | Training batch size (must be `<=` dataset size) |
| `--seq-length`, `-l` | `10` | Maximum password length |
| `--layer-dim`, `-d` | `128` | Hidden layer dimension for generator and critic |
| `--critic-iters`, `-c` | `10` | Critic updates per generator update |
| `--lambda`, `-p` | `10.0` | WGAN-GP gradient penalty coefficient (float `>= 0`) |
| `--learning-rate` | `1e-4` | Adam optimizer learning rate |
| `--max-vocab-size` | `2048` | Maximum character vocabulary size (including `unk`) |
| `--encoding` | `utf-8` | Text encoding for reading `--training-data` |
| `--seed` | `None` | Optional random seed for reproducibility |
| `--storage` | `auto` | Dataset storage: `memory` (compact `uint8`/`uint16` array), `disk` (streaming `memmap`), or `auto` |
| `--cache-dir` | `<output-dir>/.cache` | Directory for temporary disk-backed `.mmap` dataset cache |
| `--max-dataset-ram-mb` | `None` | RAM cap (MiB) for encoded dataset before `auto` switches to `disk` |
| `--chunk-size` | `65536` | Rows read per sequential chunk in `disk` mode |
| `--jsd-sample-size` | `200000` | Max reservoir sample size for baseline/reference JSD evaluation (`0` disables) |
| `--keep-cache` | default on | Keep the `.mmap` dataset cache on disk for later `--resume` runs |
| `--delete-cache` | off | Delete the persisted dataset cache when training finishes |
| `--rebuild-cache` | off | Rebuild the disk dataset cache from `--training-data` even if one exists |
| `--resume` | off | Resume from the latest checkpoint and `training_state.json` in `--output-dir` |
| `--resume-from PATH` | `None` | Resume from an explicit checkpoint prefix (without `.meta`) |

If you train with a custom `--seq-length` or `--layer-dim`, pass the same values to `sample.py`.

#### Resuming Interrupted Training (`--resume`)

`train.py` keeps everything needed on disk in `--output-dir` by default (pass `--delete-cache` only if you want to remove the encoded cache after finishing):

- `checkpoints/checkpoint_<step>.ckpt.*` — model weights (also saved automatically on `Ctrl+C`!)
- `run_params.txt` — human-readable `key=value` execution parameters, **automatically reloaded on `--resume`** (any explicit CLI flag overrides the saved value)
- `training_state.json` — current step, hyperparameters, vocab size, RNG state, and cache path
- `.cache/dataset.mmap`, `.cache/dataset_meta.json`, `.cache/sample_lines.txt` — persistent encoded dataset and bounded JSD reservoir sample (so resuming skips re-scanning multi-GB wordlists and even works if the raw wordlist was moved!)
- `charmap.pickle`, `inv_charmap.pickle`, and `log.pkl` — restored seamlessly so plots continue across runs

```bash
# Resume cleanly using saved run_params.txt and cached dataset (works for local and --lan-coordinator)
python3 train.py -o output --resume

# Resume and override specific flags (e.g. extend iterations; prefer starting fresh if changing --batch-size)
python3 train.py -o output --resume --iters 400000

# Resume from a specific checkpoint prefix
python3 train.py -o output --resume-from output/checkpoints/checkpoint_50000.ckpt
```

#### Low-RAM Training on Huge Dictionaries (Multi-GB Wordlists)

`train.py` uses a two-pass encoder (`utils.prepare_training_dataset`) that eliminates Python `str` lists in RAM:

- **Compact `memory` mode**: packs passwords into a single `uint8` (vocab ≤ 256) or `uint16` NumPy array (~10 bytes/password instead of ~70+ bytes/password as Python strings).
- **Disk-backed `disk` mode**: streams encoded rows into a flat `.mmap` file and reads shuffled chunks of `--chunk-size` rows (~640 KiB per chunk), keeping Python RAM flat even on tens of gigabytes of passwords.
- **`auto` mode (default)**: automatically selects `disk` when the encoded array would exceed 25% of available RAM (or `--max-dataset-ram-mb`).
- **Lean JSD metrics**: `NgramLanguageModel` stores only count tables (not raw sample tuples) and evaluates baseline/reference JSD on a bounded reservoir sample (`--jsd-sample-size`).

```bash
python3 train.py \
    -i huge_wordlist.txt -o output \
    --storage disk --cache-dir /fast-ssd/passgan_cache \
    --chunk-size 65536 --jsd-sample-size 100000 \
    --batch-size 64
```

## Multi-GPU, Multi-CPU, All Power (CPU+GPU), and LAN Cluster

All acceleration modes keep `models.py` and default training parameters unchanged. For a complete user-oriented performance and convergence playbook, see **[TUNING.md](TUNING.md)**.

> **⚠️ Performance Warning — One Powerful Single GPU Beats Distributed Training for PassGAN**
>
> Due to the **nature of the PassGAN model**, **a single powerful NVIDIA GPU (`--device gpu`) is consistently faster than `--device multi-gpu`, `--device all` (CPU+GPU), `--device multi-cpu`, and multi-computer LAN training** on almost every dictionary and hardware setup.
>
> **Why?** PassGAN is a **tiny 1D ResNet** (`layer_dim=128`, `seq_length=10–12`, only ~1M parameters per network), while default WGAN-GP training runs **`200,000 × (10 critic + 1 generator) = 2,200,000` tiny synchronous updates** (each critic step executes `1× Generator` + `3× Discriminator` + double backpropagation). Every single update finishes its GPU math in **sub-millisecond to low-millisecond time** — meaning PassGAN is **latency- and synchronization-bound, NOT compute-bound**.
>
> | Mode | Why it is usually slower than `--device gpu` | When it still makes sense |
> | --- | --- | --- |
> | **`--device gpu` (Recommended)** | No cross-device barrier, no PCIe gradient exchange, weights/Adam slots and compact datasets (`<= 256 MiB`) stay in one GPU's VRAM, plus TF32 and native `NCW` Conv1D. | **Best choice for almost all training and fast single-GPU sampling.** |
> | **`--device multi-gpu`** | Even with fused flat-buffer gradient packing, colocated gradients, and per-GPU dataset replication, cross-GPU PCIe copy + stream synchronization latency exceeds the compute saved on a tiny Conv1D model. | Very large global batches (`512`–`1024+`), NVLink rigs, or `sample.py` when batch size saturates each GPU. (For training on multi-GPU hosts, **running separate experiments in parallel** via `CUDA_VISIBLE_DEVICES=0` / `1` beats synchronizing one `tf.Session`.) |
> | **`--device all` (CPU+GPU)** | Synchronous barriers force the fast GPU to **wait for the much slower CPU tower** and host↔device PCIe transfers on every step, pulling GPU utilization down. | Only for experimentation when GPU compute is unavailable or heavily constrained. |
> | **`--device multi-cpu`** | CPUs have orders of magnitude lower throughput than modern GPUs for Conv1D + double-backprop; adding logical CPU towers also introduces gradient-averaging overhead and risks thread/cache contention. | Machines with **no NVIDIA GPU** (always prefer a single GPU if you have one). |
> | **LAN Training (`cluster.py`)** | Network round-trips and HTTP weight/gradient transfers are orders of magnitude slower than the millisecond-scale step time of a small ResNet. | Distributed **experiments** or when pooling machines that have no single strong GPU. (By contrast, **LAN sampling** in `sample.py` *scales well* because shards are independent and require no per-step gradient sync.) |
>
> **Bottom line:** For **training**, invest in **one strong GPU** (`--device gpu --xla --eval-every 1000 --plot-every 1000 --no-plots`) instead of splitting a single run across multiple GPUs, CPUs, or LAN nodes. For **massive password generation (`sample.py`)**, GPU-only or independent LAN sampling shards scale cleanly because there are no gradients to synchronize.

### Compute Device Flags (`sample.py`, `train.py`, `cluster.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--auto-batch-size` | off | Detect local GPU VRAM (`nvidia-smi`) & RAM and auto-pick the largest safe power-of-two batch size |
| `--xla` | off | Enable TensorFlow XLA JIT compilation (`global_jit_level=ON_1`) |
| `--no-tf32` | off | Disable TensorFloat-32 (TF32) execution on Ampere/Ada+ GPUs (checkpoints always stay FP32) |
| `--no-grad-packing` | off | Disable fused flat-buffer gradient packing during multi-device reduction |
| `--no-fast-conv` | off | Disable native `NCW` Conv1D layout on GPU towers (fallback to `NWC` transposes) |
| `--eval-every` | `100` | (`train.py`) Run sample/JSD eval every N iterations (raise to `1000+` for much faster training) |
| `--plot-every` | `100` | (`train.py`) Flush `log.pkl`/plots every N iterations |
| `--no-plots` | off | (`train.py`) Skip Matplotlib JPEG generation (keeps `log.pkl` & live metrics) |
| `--no-prefetch` | off | (`train.py`) Disable background batch prefetch thread |
| `--lan-adaptive-shards` | off | Dynamically scale LAN sampling shard sizes to worker throughput (prevents stragglers) |
| `--lan-compress` | off | Zlib-compress LAN training weight/gradient frames (helps slow Wi-Fi / 100 Mbps links) |
| `--device` | `auto` | `auto`, `cpu`, `gpu`, `multi-cpu`, `multi-gpu`, or `all` (GPUs + CPU together) |
| `--num-gpus` | all detected | Cap number of GPUs used |
| `--num-cpus` | auto | Logical CPU tower count for `multi-cpu` or `all` |
| `--cpu-threads` | auto | Intra-op threads per CPU tower |
| `--inter-op-threads` | auto | Inter-op thread pool size |
| `--gpu-weight` | `1.0` | Relative batch weight per GPU in multi-device/`all` mode |
| `--cpu-weight` | `0.25` | Relative batch weight per CPU tower in `all` mode |
| `--no-gpu-memory-growth` | off | Pre-allocate full GPU memory instead of growing on demand |
| `--gpu-memory-fraction` | `None` | Optional per-process VRAM fraction in `(0, 1]` |

Examples (same `--device` flags work for `train.py` and `sample.py`):

```bash
# Multi-GPU
python3 sample.py -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device multi-gpu --batch-size 2048 -n 10000000 -o gen_passwords.txt

# Multi-CPU (4 logical CPU towers, tuned threads)
python3 train.py -i data/train.txt -o output \
    --device multi-cpu --num-cpus 4 --batch-size 64

# All local power (all GPUs + CPU weighted so CPU doesn't stall GPUs)
python3 train.py -i data/train.txt -o output \
    --device all --gpu-weight 1.0 --cpu-weight 0.25 --batch-size 128

# Max power: 1 CPU (20 threads) + 1 GPU, ~90% VRAM/weight (instead of default 0.25 CPU weight)
python3 sample.py -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device all --num-gpus 1 --num-cpus 1 --cpu-threads 20 --inter-op-threads 4 \
    --gpu-weight 1.0 --cpu-weight 0.9 --gpu-memory-fraction 0.9 \
    --batch-size 4096 --flush-every 2000 -n 100000000 -o gen_passwords.txt

python3 train.py -i data/train.txt -o output \
    --device all --num-gpus 1 --num-cpus 1 --cpu-threads 20 --inter-op-threads 4 \
    --gpu-weight 1.0 --cpu-weight 0.9 --gpu-memory-fraction 0.9 \
    --batch-size 256

# Full GPU power + complementary CPU (20 threads assisting without stalling GPU)
python3 sample.py -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device all --num-cpus 1 --cpu-threads 20 --inter-op-threads 4 \
    --gpu-weight 1.0 --cpu-weight 0.15 --no-gpu-memory-growth \
    --batch-size 4096 --flush-every 2000 -n 100000000 -o gen_passwords.txt

python3 train.py -i data/train.txt -o output \
    --device all --num-cpus 1 --cpu-threads 20 --inter-op-threads 4 \
    --gpu-weight 1.0 --cpu-weight 0.15 --no-gpu-memory-growth \
    --batch-size 256
```

> **Tip:** Default `--cpu-weight 0.25` assigns only 20% of each batch to the CPU (`0.25 / (1.0 + 0.25)`). Raise `--cpu-weight` (e.g. `0.9`), set `--cpu-threads` to match your core/thread count, and increase `--batch-size` for higher utilization. If the GPU starts waiting on the CPU, step `--cpu-weight` down slightly (e.g. `0.5`).
>
> **Sampling Performance Note:** On machines with a GPU, `sample.py` generates passwords **faster with GPU only** (`--device gpu` or `--device multi-gpu`) than with combined CPU+GPU (`--device all`), because each batch synchronizes all towers and the GPU ends up waiting for the slower CPU tower and host/device transfers.
>
> **Tuning `--batch-size` for Max GPU Power:** The default `--batch-size 64` underutilizes modern GPUs. Run `nvidia-smi -l 1` in another terminal and double `--batch-size` in powers of two until VRAM reaches ~85–90% or throughput plateaus (`1024 → 2048 → 4096 → 8192 → 16384` for `sample.py`, `64 → 128 → 256 → 512` for `train.py`; watch JSD/critic loss when training with large batches). On OOM, step back one level. Pair with `--device gpu` (or `multi-gpu`, where total `--batch-size` is split across GPUs) and `--no-gpu-memory-growth` on dedicated GPUs; adjust `--flush-every` (e.g. `500`) on `sample.py` to keep RAM bounded while avoiding disk bottlenecks.

### Multi-Computer LAN Sampling

On the coordinator (bind `0.0.0.0` for LAN access; pass `--no-lan-include-local` if it should only coordinate):

```bash
export PASSGAN_LAN_TOKEN="your-shared-secret"
python3 sample.py \
    -i pretrained -c pretrained/checkpoints/195000.ckpt \
    -o gen_passwords.txt -n 100000000 -b 1024 \
    --device all \
    --lan-coordinator --lan-host 0.0.0.0 --lan-port 8765 \
    --lan-shard-size 65536 --lan-lease-seconds 300
```

On each additional LAN computer (CPU, GPU, multi-GPU, or CPU+GPU):

```bash
export PASSGAN_LAN_TOKEN="your-shared-secret"
python3 cluster.py worker \
    --task sample \
    --coordinator http://COORDINATOR_IP:8765 \
    -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device all
```

Shards are streamed directly to disk on the coordinator (bounded memory). If a worker disconnects, its lease expires and the shard is reassigned automatically.

### Multi-Computer LAN Training

On the coordinator (owns authoritative parameters, dataset, JSD logs, and checkpoints):

```bash
export PASSGAN_LAN_TOKEN="your-shared-secret"
python3 train.py \
    -i data/train.txt -o output -b 64 \
    --device all \
    --lan-coordinator --lan-host 0.0.0.0 --lan-port 8765 \
    --lan-min-workers 2
```

On each LAN worker (no full dataset file required on workers):

```bash
export PASSGAN_LAN_TOKEN="your-shared-secret"
python3 cluster.py worker \
    --task train \
    --coordinator http://COORDINATOR_IP:8765 \
    --device all
```

Workers fetch versioned model weights and micro-batches over HTTP using raw little-endian binary frames (**no `pickle` over the network**), compute local critic + generator gradients, and submit finite-checked gradients for exact weighted averaging on the coordinator.

> **LAN Security Note:** Run LAN mode on a trusted private network with `--lan-token` / `PASSGAN_LAN_TOKEN` set, or tunnel through SSH/VPN for untrusted networks.

## Logging & Live Console Output

All CLIs (`sample.py`, `train.py`, `cluster.py`, `data/clean.py`) report live, color-coded timestamps, startup/TensorFlow-import notices, file sizes in MiB, first-batch/first-iteration kernel warmup confirmations, `1.0s` progress updates with `%`, rates, and ETAs so long jobs never run silently:

| Flag | Default | Description |
| --- | --- | --- |
| `--log-file PATH` | `None` | Append plain-text timestamped logs (ANSI codes stripped, flushed live for `tail -f`) |
| `--no-color` | off | Disable ANSI console colors (also respects `NO_COLOR` env var) |
| `--verbose` | off | Print extra `DEBUG` messages (e.g., shard assignments, weight syncs) |

```basapython3 sample.py -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device gpu --batch-size 4096 -n 10000000 -o gen_passwords.txt \
    --log-file logs/sample.log

python3 train.py -i data/train.txt -o output \
    --storage auto --log-file logs/train.log
```

## Running Unit Tests

Tests use Python's standard `unittest` framework (**89 tests** across 9 modules under `tests/`):

```bash
python3 -m unittest discover -s tests -v
```

Tests cover dataset streaming/filtering, low-RAM `uint8`/disk-backed `memmap` encoding and reservoir sampling, persistent cache reload and `--resume` / `run_params.txt` / `training_state.json` validation, `nvidia-smi` VRAM parsing and `--auto-batch-size` tuning, lean n-gram count tables, character map compatibility (including all included pretrained models), `data/clean.py`, `tflib` helpers/parameter aliasing/plot state resume, layer initialization/masking, compute planning/batch splitting/memory guards, mocked multi-GPU optimizations (fused flat-buffer gradient packing, `IndexedSlices` scaling, `colocate_gradients_with_ops=True`, per-tower dataset inputs, TF32, and `force_gpu_compatible`), live loopback LAN sampling and training coordinators with adaptive shard sizing, payload compression, auth, and fault recovery, colorful logging and ANSI-stripped logfile output, and CLI argument validation. When `tensorflow` is installed, 5 conditional integration tests also verify `batch_size=1`, 3D `Linear`, masked/weightnorm `Conv1D`, multi-CPU towers, pretrained checkpoint restoration, and end-to-end training resume.

## Typical Hash-Cracking Workflow

1. Build a custom personalized wordlist and run a straight attack.
2. Apply rules to the personalized wordlist.
3. Run a straight attack using common leaked wordlists.
4. Apply rules to those wordlists.
5. Generate PassGAN candidates, merge/deduplicate with the original wordlist, and run a straight attack.
6. Continue with brute-force or mask attacks for remaining keyspace.

## Ethical Use & Responsible Behavior

PassGAN is provided strictly for **authorized security auditing**, defensive password-strength evaluation, and academic research. Do **not** generate or test password candidates against accounts, systems, or data without explicit prior written permission from the rightful owner. Always comply with applicable laws, privacy rights, and organizational policies.

## Beta Testers & Reporting Bugs / Enhancements

Beta testers are warmly welcome&mdash;especially across different NVIDIA GPUs, multi-GPU setups, high-core CPUs, huge multi-GB wordlists, and mixed LAN clusters.

- Report bugs, crashes, or feature ideas via **[GitHub Issues](https://github.com/beta6/PassGAN/issues)**.
- When opening an issue, please include the exact command used, OS/Python/TensorFlow versions, hardware summary (`python3 -c "import compute; print(compute.detect_hardware())"`), and the relevant excerpt from `--log-file` (without real leaked passwords or credentials).

## Attribution and License

Released under the [MIT License](LICENSE).

- Original WGAN-GP implementation by `@igul222` ([improved_wgan_training](https://github.com/igul222/improved_wgan_training)).
- PassGAN paper by Briland Hitaj, Paolo Gasti, Giuseppe Ateniese, and Fernando Perez-Cruz ([arXiv:1709.00440](https://arxiv.org/abs/1709.00440)).
