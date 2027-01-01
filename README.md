# PassGAN 3.0 (Keras 3 Decoder-Only Byte Transformer)

Next-generation password modeling and generation built on **Keras 3 + TensorFlow 2.22.1+** (Python **3.11–3.14**), replacing the legacy 1D ResNet WGAN-GP architecture with a **distributed-ready, byte-level causal Decoder-Only Transformer** (`transformer_model.py`, `transformer_train.py`, `transformer_sample.py`).

> **Why upgrade to PassGAN 3.0?** The new Keras 3 Decoder-Only Byte Transformer is **faster, works better, and trains far more effectively** than the legacy WGAN-GP model: one stable cross-entropy step replaces 11× adversarial critic/generator double-backprop updates, it scales cleanly across GPUs with `MirroredStrategy` + `bf16` + Flash Attention + XLA, eliminates `<unk>` tokens with raw UTF-8 bytes, and outputs exact `log P(password)` probabilities for ordered highest-probability-first enumeration.

## Included Pretrained AntiPublic Model (`antipublic12c_tf_small`)

A pretrained **PassGAN 3.0** model trained on the **AntiPublic wordlist (710M lines, max length 12 characters)** is included under **`antipublic12c_tf_small`** (`small` preset, `max_password_bytes=12`, `25,491,968` params):

```bash
# Ready-to-use ordered enumeration (highest probability guesses first)
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    --enumerate -n 500000 --beam-width 1024 --min-bytes 6 \
    -o antipublic_enum_500k.tsv

# Or generate 10M diverse candidates directly
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 10000000 -b 1024 --temperature 0.95 --top-p 0.95 --min-bytes 6 \
    -o antipublic_gen_10m.txt
```

## Why PassGAN 3.0 Replaces WGAN-GP

| Aspect | PassGAN 3.0 (Keras 3 Transformer) | Legacy WGAN-GP (`models.py`) |
| --- | --- | --- |
| **Objective** | Single causal cross-entropy step per batch | `10` critic + `1` gen (`3× Discriminator` + double-backprop) |
| **Tokenization** | Lossless raw UTF-8 bytes (`vocab_size=259`, zero `<unk>`) | Fixed `charmap.pickle` (ASCII/limited length) |
| **Multi-GPU Scaling** | Native `tf.distribute.MirroredStrategy` (NCCL AllReduce) | Manual `/GPU:0` gather (latency-bound) |
| **Multi-Node LAN** | Native `MultiWorkerMirroredStrategy` (`TF_CONFIG`) | Custom HTTP gradient server |
| **Mixed Precision & Fusion** | `mixed_bfloat16` / `mixed_float16`, Flash Attention, XLA | FP32 default, optional XLA |
| **Output & Cracking** | Random sampling, **exact `log P(password)` scoring**, **ordered beam enumeration** | Blind sampling only (no exact probabilities) |
| **Checkpoints** | `.keras` + `transformer_config.json` + `run_params.txt` + `training_state.json` | Legacy TF v1 `.ckpt` |
| **Training Stability** | Smooth cross-entropy & bits-per-byte (`bpb`) | Prone to mode collapse / WGAN-GP tuning |

For architecture rationale and alternative replacement models, see **[DISTRIBUTED_MODELS.md](DISTRIBUTED_MODELS.md)**. For system design, pipeline diagrams, KV-cache internals, and development details, see **[ARCHITECTURE.md](ARCHITECTURE.md)**. For performance and hyperparameter recipes (including **34 verified command-line examples**, `2× RTX 3060 12 GB` setups, full-speed generation, and `1× GPU` / `2× GPU` / `38 CPU thread` benchmarks), see **[TUNING.md](TUNING.md)**. For versioned changes and features see **[CHANGELOG.md](CHANGELOG.md)**; for bug root causes and test error logs see **[BUGFIXES.md](BUGFIXES.md)**.

## Architecture & Model Presets

Pure Keras 3 Functional model (`passgan_decoder_transformer`) using Pre-LN causal decoder blocks (`LayerNormalization(1e-5)` → `MultiHeadAttention(key_dim=d_model // n_heads, use_causal_mask=True, flash_attention=None)` → residual → `LayerNormalization` → 2-layer `Dense` FFN → residual), learned positional embeddings (`LearnedPositionEmbedding`), and a **`float32` `lm_head`** (`use_bias=False`) for numerically stable softmax/cross-entropy under `bf16`/`fp16`.

- Special tokens: `0..255` = raw UTF-8 bytes, `PAD=256`, `BOS=257`, `EOS=258` (unpadded `vocab_size=259`; `transformer_train.py` defaults to `--vocab-align 8` → `264` for Tensor Core alignment, masking padded rows at inference).
- Input length: `block_size = max_password_bytes + 1` (padded right with `PAD`, masked via `sample_weight`).

| Preset | Layers | `d_model` | Heads | `ff_dim` | Default `max_password_bytes` | Params (`v=259` / `v=264`) | Target Hardware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `tiny` | 2 | 128 | 4 | 512 | 32 | `467,328` / `468,608` | CPU / fast smoke tests |
| `micro` | 4 | 256 | 4 | 1,024 | 16 | `3,296,512` / `3,299,072` | 2–4 GB / older GPUs & fast CPU |
| `mini` | 6 | 384 | 6 | 1,536 | 16 | `10,852,992` / `10,856,832` | 4–6 GB / modest GPUs |
| `small` | 8 | 512 | 8 | 2,048 | 64 | `25,518,592` / `25,523,712` | 1× 8 GB GPU (e.g., RTX 4060) |
| `medium` | 12 | 768 | 12 | 3,072 | 64 | `85,503,744` / `85,511,424` | 2×–4× GPUs (`MirroredStrategy`) |
| `large` | 16 | 1,024 | 16 | 4,096 | 64 | `202,138,624` / `202,148,864` | 4×–8× NVLink GPUs |

*(All architecture values can be overridden individually via `--max-password-bytes`, `--n-layers`, `--d-model`, `--n-heads`, `--ff-dim`, `--dropout`, and `--activation`.)*

## Installation

### Requirements

- Python **3.11–3.14** (TensorFlow `2.22.1+` adds official Python 3.14 support)
- TensorFlow `>=2.22.1,<3.0.0`, Keras `>=3.12.0,<4.0.0`, **NumPy `>=2.1.0,<2.6.0`**

> **Important (NumPy pin):** `requirements.txt` pins `numpy>=2.1.0,<2.6.0` because NumPy `2.6.0` breaks TensorFlow `2.22.x` on import (`AttributeError: 'builtin_function_or_method' object has no attribute '_tf_api_names'`, tracked upstream in `tensorflow#131900`).

### Option 1: Virtual Environment (`venv`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Option 2: Conda (Python 3.14)

```bash
conda create --name passgan3 python=3.14
conda activate passgan3
pip install --upgrade pip
pip install -r requirements.txt
```

- **CPU-only install:** replace `tensorflow[and-cuda]>=2.22.1,<3.0.0` with `tensorflow-cpu>=2.22.1,<3.0.0`.
- **CUDA 13 systems:** substitute `tensorflow-cuda13>=2.22.1,<3.0.0`.
- **Optional JAX backend (`--backend jax`):** Keras `3.16`'s TensorFlow backend does **not** support Flash Attention (`is_flash_attention_enabled()` stays `None`). To run with native XLA/Flash Attention on JAX, install `pip install -U "jax[cuda12]"` (or `"jax[cuda13]"`) and pass `--backend jax`.
- **TensorBoard:** no longer bundled with TensorFlow `2.22+`; run `pip install tensorboard` if needed.

Verify GPU detection and versions:

```bash
python3 -c "import tensorflow as tf, keras, numpy as np; print('TF', tf.__version__, 'Keras', keras.__version__, 'NumPy', np.__version__, 'GPUs', tf.config.list_physical_devices('GPU'))"
```

## Quick Start

### 1. Prepare & Shuffle Your Wordlist *(Critical!)*

`data/clean.py` optionally filters raw dictionaries to printable ASCII lines of bounded length (you can also feed UTF-8 files directly into `transformer_train.py`, since `ByteTokenizer` encodes raw UTF-8 bytes without `<unk>`):

```bash
python3 data/clean.py raw_wordlist.txt data/train.txt --max-length 12
```

> **⚠️ Always Shuffle Sorted Dictionaries Once on Disk Before Training!**
>
> Public dumps such as `antipublic` are usually **ASCII-sorted** (symbols & digits `0–9` come **millions of lines before** letters `a–z`). A streaming `--shuffle-buffer` only mixes a small sliding window, and `--resume` restarts `tf.data.TextLineDataset` from **line 0** — so an unshuffled file makes the model train mostly on numbers and emit **nearly all-digit passwords** even after 50k steps!
>
> ```bash
> # Check if your file is sorted (top mostly symbols/numbers, bottom mostly z...):
> head -n 20 data/antipublic12c && echo "---" && tail -n 20 data/antipublic12c
>
> # Shuffle once on disk before training:
> shuf data/antipublic12c -o data/antipublic12c_shuf.txt
> ```

### 2. Train the Byte-Level Decoder-Only Transformer

```bash
# Single 8 GB GPU (e.g., RTX 4060) on a shuffled 12-char dictionary
python3 transformer_train.py \
    -i data/antipublic12c_shuf.txt \
    -o antipublic12c_tf_small \
    --preset small \
    --max-password-bytes 12 \
    --batch-size 1024 \
    --grad-accum-steps 2 \
    --steps 100000 \
    --save-every 5000 \
    --learning-rate 3e-4 \
    --warmup-steps 1000 \
    --weight-decay 0.01 \
    --shuffle-buffer 262144 \
    --strategy gpu \
    --cpu-threads 20 \
    --inter-op-threads 4 \
    --precision bf16 \
    --log-file logs/antipublic_tf_small.log

# Multi-GPU workstation (MirroredStrategy NCCL AllReduce; --batch-size is per GPU)
python3 transformer_train.py \
    -i data/antipublic12c_shuf.txt \
    -o antipublic12c_tf_med \
    --preset medium \
    --max-password-bytes 12 \
    --batch-size 1024 \
    --grad-accum-steps 2 \
    --steps 100000 \
    --save-every 5000 \
    --learning-rate 2e-4 \
    --warmup-steps 1000 \
    --weight-decay 0.01 \
    --shuffle-buffer 262144 \
    --strategy mirrored \
    --cpu-threads 20 \
    --inter-op-threads 4 \
    --precision bf16 \
    --log-file logs/antipublic_tf_med.log
```

**Output directory layout** (`-o <output_dir>`):

```text
<output_dir>/
  transformer_config.json    # Saved TransformerConfig (auto-loaded by --resume & transformer_sample.py)
  run_params.txt             # Saved CLI flags (auto-loaded by --resume; explicit flags override)
  training_state.json        # Latest step, loss, checkpoint path, and runtime metadata
  checkpoints/
    model_<step>.keras       # Periodic checkpoints (--save-every)
    latest.keras             # Always points to the newest saved checkpoint (incl. Ctrl+C save)
```

### 3. Resume Interrupted Training (1 GPU + 20 Host CPU Threads)

`transformer_train.py` saves `transformer_config.json`, `run_params.txt`, `training_state.json`, and `checkpoints/latest.keras` (plus an emergency save on `Ctrl+C`). Pass `--resume` to continue; any explicit CLI flag overrides `run_params.txt`:

```bash
python3 transformer_train.py \
    -o antipublic12c_tf_med \
    --resume \
    --strategy gpu \
    --cpu-threads 20 \
    --inter-op-threads 4 \
    --precision bf16 \
    --steps 200000 \
    --log-file logs/antipublic_tf_resume.log
```

### 4. Sample, Score, and Ordered-Enumerate Passwords

```bash
# Random / filtered sampling
python3 transformer_sample.py \
    -m antipublic12c_tf_med/checkpoints/latest.keras \
    -n 10000000 -b 1024 --temperature 0.95 --top-p 0.95 --min-bytes 6 \
    --precision bf16 -o antipublic_gen_10m.txt --log-file logs/sample.log

# Ordered beam enumeration (highest probability guesses first -> "<log_prob>\t<password>")
python3 transformer_sample.py \
    -m antipublic12c_tf_med/checkpoints/latest.keras \
    --enumerate -n 500000 --beam-width 1024 --min-bytes 6 \
    --precision bf16 -o antipublic_enum_500k.tsv --log-file logs/enum.log

# Strip score column for hashcat / John the Ripper
cut -f2 antipublic_enum_500k.tsv > antipublic_enum_500k.txt

# Score an existing candidate wordlist by exact log P(password), sorted descending
python3 transformer_sample.py \
    -m antipublic12c_tf_med/checkpoints/latest.keras \
    --score-file candidates.txt -b 1024 \
    -o scored_candidates.tsv
```

### 5. Using `transformer_model.py` as a Python Library

```python
import transformer_model as tm

cfg = tm.TransformerConfig.from_preset("small", max_password_bytes=12)
tok = tm.ByteTokenizer(max_password_bytes=cfg.max_password_bytes)
print(f"Estimated parameters: {tm.estimate_param_count(cfg):,}")

tm.configure_runtime(precision="auto", flash_attention=True, xla_jit=True, cpu_threads=20, inter_op_threads=4)
strategy = tm.build_strategy("auto")
with strategy.scope():
    model = tm.build_decoder_transformer(cfg)
    tm.compile_transformer(model, learning_rate=3e-4, warmup_steps=1000, total_steps=100000)

# Encode a batch right-padded with PAD and masked via sample_weight
x, y, sample_weight = tok.encode_batch(["Pass1234", "Summer2026!"])
```

### 6. Two-Stage Transfer Learning & Distillation

Bootstrap the Transformer from synthetic output or fine-tune from an existing `.keras` checkpoint:

```bash
# Mix synthetic samples before real training data in a single streaming run
python3 transformer_train.py \
    -i data/real_target.txt \
    --pretrain-samples passgan_samples.txt \
    -o out_distilled --preset small --max-password-bytes 12 \
    --batch-size 1024 --steps 50000

# Stage 2: fine-tune a pretrained .keras model on a specialized dictionary
python3 transformer_train.py \
    -i data/specialized.txt \
    --init-from out_distilled/checkpoints/latest.keras \
    -o out_finetuned --learning-rate 5e-5 --warmup-steps 200 \
    --batch-size 512 --steps 20000
```

### 7. Low-Resource Sampling & Powerful Low-Memory Training

Use `--low-memory` when RAM, VRAM, or disk space is tight (no model architecture changes):

```bash
# Low-resource sampling to file (auto-caps batch=64, beam=64, threads, disables XLA, OOM backoff)
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 100000 --low-memory --device cpu \
    -o pass.txt --log-file logs/sample_low.log

# Stream directly to stdout (logs move cleanly to stderr) — O(batch_size) RAM
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 100000 --low-memory --stdout | head -n 1000

# Stream output to stderr (logs move cleanly to stdout)
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 1000 --low-memory --stderr

# Best low-resource command line for powerful GPU training (large effective batch, tiny RAM/disk footprint)
python3 transformer_train.py \
    -i data/antipublic12c_shuf.txt -o antipublic12c_tf_small_low \
    --preset small --max-password-bytes 12 --low-memory \
    --batch-size 256 --grad-accum-steps 8 \
    --shuffle-buffer 16384 --prefetch-buffer 1 --keep-checkpoints 2 \
    --steps 100000 --save-every 5000 \
    --learning-rate 3e-4 --warmup-steps 1000 --weight-decay 0.01 \
    --strategy gpu --precision bf16 --cpu-threads 4 --inter-op-threads 2 \
    --log-file logs/train_powerful_lowmem.log
```

> **Hardware rule of thumb:** Both **sampling** and **training** run much faster on a **GPU (or multiple GPUs)** than on dozens of CPU cores—Transformer matmuls and the on-GPU XLA `tf.while_loop` sampler rely on Tensor Cores and high GPU memory bandwidth. Keep `--cpu-threads` focused on data feeding (training) or byte decoding (sampling), and avoid `--low-memory` / `--no-xla` when you want maximum GPU speed.

> **Power & thermal safety (80%–90%):** Before long GPU runs, cap your RTX 3060 12 GB cards to ~85% of their `170 W` TDP (`sudo nvidia-smi -i 0,1 -pm 1 && sudo nvidia-smi -i 0,1 -pl 145`; use `136 W` for 80% or `153 W` for 90%), and cap CPU threads (`--cpu-threads 30` on 38 threads / `14` per sampling worker, plus matching `OMP`/`MKL`/`OPENBLAS_NUM_THREADS`). See **[TUNING.md §5](TUNING.md)** for full details and reset commands.

See **[TUNING.md](TUNING.md)** for full CPU-only, low-disk, unsorted `--score-file --no-sort`, external merge-sort, `2× RTX 3060 12 GB` + `38 CPU / 40 GB RAM` benchmark commands (Examples 27–31), **full-speed parallel GPU generation examples (Examples 32–34)**, and legacy `sample.py --low-memory` examples.

To run the combined **100M AntiPublic sampling + CrackStation human-only wordlist download/shuffle/train** workflow in one script, see **[run_antipublic_100m_and_crackstation.sh](run_antipublic_100m_and_crackstation.sh)**. For dedicated **2× RTX 3060 12 GB `MirroredStrategy` training on an already-shuffled `data/crackstation.txt` at 80% GPU power (`136 W`, `mini` preset, auto-resume, direct conda `passgan3` binary, `STRICT_POWER_LIMIT=0` default)**, see **[train_crackstation_2x3060_mirrored_80pct.sh](train_crackstation_2x3060_mirrored_80pct.sh)**.

## CLI Reference

### `transformer_train.py`

| Flag | Default | Description |
| --- | --- | --- |
| `-i`, `--training-data` | *(required unless resuming)* | Path to target password wordlist (one password per line) |
| `-o`, `--output-dir` | *(required)* | Output directory for `.keras` checkpoints, `transformer_config.json`, `run_params.txt`, and `training_state.json` |
| `--pretrain-samples` | `None` | Optional synthetic sample file streamed before `--training-data` for distillation |
| `--encoding` | `utf-8` | Input text encoding |
| `--truncate` | off | Truncate lines longer than `--max-password-bytes` instead of skipping them |
| `--preset` | `small` | Architecture preset: `tiny`, `micro`, `mini`, `small`, `medium`, or `large` |
| `--vocab-align` | `8` | Align `vocab_size` upward (`8` → `264`, `16` → `272`, `64` → `320`) for Tensor Core GEMMs; use `1` for unpadded `259` |
| `--max-password-bytes` | preset (`32`/`64`) | Max password length in UTF-8 bytes (`block_size = max_password_bytes + 1`) |
| `--n-layers` | preset | Number of causal decoder blocks |
| `--d-model` | preset | Model hidden dimension (must be divisible by `--n-heads`) |
| `--n-heads` | preset | Number of attention heads |
| `--ff-dim` | preset | Feed-forward hidden dimension |
| `--dropout` | preset (`0.0`) | Dropout probability in `[0, 1)` |
| `--activation` | `gelu` | FFN activation: `gelu`, `silu`, or `relu` |
| `-b`, `--batch-size` | `256` (`32` w/ `--low-memory`) | **Per-replica** batch size (`global_batch = batch_size × replicas`) |
| `--grad-accum-steps` | `1` (`8` w/ `--low-memory`) | Accumulate gradients across N micro-batches (`effective_batch = global_batch × grad_accum_steps`; uses `DistributedAdamW` under `MirroredStrategy` / multi-replica strategies) |
| `-n`, `--steps` | `50000` | Total optimizer steps |
| `-s`, `--save-every` | `2000` | Save `checkpoints/model_<step>.keras` atomically and hard-link `checkpoints/latest.keras` every N steps |
| `--keep-checkpoints` | keep all (`2` w/ `--low-memory`) | Keep only the newest N periodic `model_<step>.keras` checkpoints (never removes `latest.keras`) |
| `--steps-per-execution` | `16` single-GPU / `1` multi-GPU, CPU, or `--low-memory` | Batches run per Python/callback round-trip (clamped to `1` on multi-replica TF strategies due to a Keras `3.16`/TF `2.22` `multi_step_on_iterator` bug; auto-adjusted to divide `remaining_steps` and capped at `--save-every`) |
| `--learning-rate` | `3e-4` | Peak AdamW learning rate (linear warmup + cosine decay) |
| `--weight-decay` | `0.01` | AdamW weight decay (biases, norm params, and embeddings excluded when supported) |
| `--warmup-steps` | `500` | Linear warmup steps |
| `--min-lr-ratio` | `0.1` | Cosine decay floor as a fraction of peak learning rate |
| `--clipnorm` | `1.0` | Per-variable gradient clipping norm |
| `--shuffle-buffer` | `131072` (`8192` w/ `--low-memory`) | Bounded streaming reservoir shuffle buffer size in lines (`0` disables shuffling) |
| `--prefetch-buffer` | `AUTOTUNE` (`1` w/ `--low-memory`) | Prefetched `tf.data` batches kept in RAM (`0` disables prefetching) |
| `--seed` | `None` | Optional random seed for reproducibility |
| `--low-memory` | off | Conservative RAM/VRAM/disk preset (`batch=32`, `grad_accum=8`, `shuffle=8192`, `prefetch=1`, `keep_checkpoints=2`, caps threads, disables XLA) |
| `--backend` | `auto` | Keras 3 backend: `auto` (respects `KERAS_BACKEND`, else `tensorflow`), `tensorflow`, or `jax` |
| `--strategy` | `auto` | `auto` (`MirroredStrategy` if >1 GPU), `gpu`, `cpu`, `mirrored`, or `multi-worker` |
| `--precision` | `auto` | `auto` (`bf16` SM ≥ 8.0, `fp16` SM 7.x Volta/Turing, `fp32` SM < 7.0 Pascal/Maxwell or CPU), `bf16`, `fp16`, or `fp32` |
| `--cpu-threads` | auto | CPU threads for parallel C++ `tf.data` ingestion/tokenization (`private_threadpool_size`) and TF intra-op pool |
| `--inter-op-threads` | auto | TensorFlow inter-op parallelism thread pool size |
| `--no-flash-attention` | off | Disable global `keras.config.enable_flash_attention()` |
| `--no-xla` | off | Disable XLA JIT compilation (`jit_compile=False`; also automatically disabled when `num_replicas > 1`) |
| `--init-from` | `None` | Initialize weights from an existing `.keras` model for stage-2 fine-tuning |
| `--resume` | off | Resume from `checkpoints/latest.keras` using saved `run_params.txt` and `transformer_config.json` |
| `--resume-from` | `None` | Resume from an explicit `.keras` checkpoint path |

### `transformer_sample.py`

| Flag | Default | Description |
| --- | --- | --- |
| `-m`, `--model` | *(required)* | Path to a trained `.keras` model file |
| `-c`, `--config` | auto-detected | Path to `transformer_config.json` (auto-located next to the model or its parent dir) |
| `-o`, `--output` | `gen_passwords.txt` | Output file path, `-` / `stdout`, or `stderr` |
| `--stdout` | off | Write output lines to `stdout` (logs move to `stderr`; handles `BrokenPipeError`) |
| `--stderr` | off | Write output lines to `stderr` (logs move to `stdout`; handles `BrokenPipeError`) |
| `--append` | off | Append to `--output` instead of overwriting (file output only) |
| `--flush-every` | `1` | Flush output stream every N batches |
| `-n`, `--num-samples` | `100000` | Number of passwords to sample or enumerate |
| `-b`, `--batch-size` | `512` (`64` w/ `--low-memory`) | Batch size for sampling, scoring, or chunked enumeration (auto-halves on OOM) |
| `--temperature` | `1.0` | Sampling temperature (`0.0` = deterministic greedy decoding) |
| `--top-k` | `None` | Restrict sampling to top `k` tokens at each step |
| `--top-p` | `None` | Nucleus sampling cumulative probability threshold in `(0, 1]` |
| `--prefix` | `""` | Optional conditioning prefix string |
| `--min-bytes` | `1` | Minimum generated password length in bytes before `EOS` is allowed |
| `--allow-invalid-utf8` | off | Emit replacement characters instead of skipping invalid UTF-8 byte sequences |
| `--seed` | `None` | Optional sampling seed |
| `--score-file` | `None` | Stream-score candidates by exact `log P(password)` (external merge-sorted descending unless `--no-sort`) |
| `--no-sort` | off | With `--score-file`, stream scores in input order using `O(batch_size)` RAM and no temp files |
| `--sort-chunk-size` | `100000` (`25000` w/ `--low-memory`) | Max scored entries held in RAM per external-sort run |
| `--enumerate` | off | Chunked beam-search ordered enumeration (outputs `<log_prob>\t<password>`, highest probability first) |
| `--beam-width` | `256` (`64` w/ `--low-memory`) | Active hypotheses retained per position during `--enumerate` |
| `--low-memory` | off | Conservative preset (`batch=64`, `beam=64`, `sort_chunk=25000`, caps threads, disables XLA) |
| `--backend` | `auto` | Keras 3 backend: `auto` (`KERAS_BACKEND` or `tensorflow`), `tensorflow`, or `jax` |
| `--device` | `auto` | Execution device override: `auto`, `cpu` (hides GPUs to avoid VRAM allocation), or `gpu` |
| `--precision` | `auto` | `auto`, `bf16`, `fp16`, or `fp32` |
| `--cpu-threads` | auto (`min(4, cores)` w/ `--low-memory`) | TF intra-op CPU thread pool size |
| `--inter-op-threads` | auto (`2` w/ `--low-memory`) | TF inter-op CPU thread pool size |
| `--no-flash-attention` | off | Disable global Keras Flash Attention |
| `--no-xla` | off | Disable XLA JIT compilation for forward calls |
| `--no-kv-cache` | off | Disable the default weight-sharing KV-cache sampler (uses full-window `tf.while_loop`) |

### `data/clean.py`

| Flag | Default | Description |
| --- | --- | --- |
| `input_file` | *(required)* | Raw input wordlist path |
| `output_file` | *(required)* | Cleaned output wordlist path |
| `--max-length`, `-l` | `10` | Maximum password length to keep |
| `--allow-spaces` | off | Keep lines containing ASCII space characters |

### Shared Logging Flags (`console.py`)

All CLIs (`transformer_train.py`, `transformer_sample.py`, `data/clean.py`) accept:

| Flag | Default | Description |
| --- | --- | --- |
| `--log-file PATH` | `None` | Append plain-text timestamped logs (ANSI codes stripped, live-flushed for `tail -f`) |
| `--no-color` | off | Disable ANSI console colors (also respects `NO_COLOR`) |
| `--verbose` | off | Print additional `DEBUG` messages |

## Distributed Training (`MirroredStrategy` & `MultiWorkerMirroredStrategy`)

- **Multi-GPU (single host):** Use `--strategy mirrored` (or `--strategy auto` when >1 GPU is visible). Keras 3 + TensorFlow 2.22+ uses NCCL AllReduce across GPUs. Remember that **`--batch-size` is per replica** (`effective_batch = batch_size × num_gpus × grad_accum_steps`). When `--grad-accum-steps > 1`, `compile_transformer()` automatically selects registered `DistributedAdamW` (avoiding Keras `3.16.0`'s `merge_call`-inside-`tf.cond` crash and reducing accumulated gradients **once per optimizer step** via `batch_reduce_to(ReduceOp.SUM)`). `transformer_train.py` also sets `AutoShardPolicy.DATA` for single-file inputs, disables `jit_compile` when `num_replicas > 1`, and clamps `steps_per_execution=1` (also enforced in `compile_transformer()`) to avoid Keras `3.16.0`/TF `2.22.1`'s `multi_step_on_iterator` crash (`InvalidArgumentError: un-fed while/cond/Placeholder_*`). Note: distributed gradient accumulation supports `--clipnorm`/`clipvalue` and raises `NotImplementedError` on `global_clipnorm`.
- **Multi-Node LAN:** Set `TF_CONFIG` on each machine and run `--strategy multi-worker` with large effective batches (`--grad-accum-steps 4`–`16`) to amortize Ethernet latency:
  ```bash
  export TF_CONFIG='{"cluster":{"worker":["10.0.0.1:12345","10.0.0.2:12345"]},"task":{"type":"worker","index":0}}'
  python3 transformer_train.py -i data/train.txt -o out_lan \
      --preset medium --max-password-bytes 12 --batch-size 512 --grad-accum-steps 8 \
      --strategy multi-worker --precision bf16
  ```
- **Host CPU threads:** Leave model compute on GPU (`--strategy gpu` or `mirrored`) and pass `--cpu-threads <cores> --inter-op-threads 4` so the multi-threaded C++ `tf.data` pipeline reads, filters, shuffles, and byte-encodes batches in parallel across all cores without stalling the GPU.

## Legacy v1 Pretrained Checkpoints (Compatibility Note)

The repository still retains `models.py`, `train.py`, `sample.py`, `compute.py`, `distributed.py`, `cluster.py`, and the legacy TF v1 `.ckpt` models (`pretrained`, `commonu11`, `csho10`) solely for backward compatibility and exporting synthetic distillation corpora into `transformer_train.py --pretrain-samples`:

```bash
python3 sample.py -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --device gpu --batch-size 4096 -n 50000000 -o passgan_samples.txt
```

## Running Unit Tests

Tests use Python's standard `unittest` framework (**112 tests** across 10 modules under `tests/`):

```bash
python3 -m unittest discover -s tests -v
```

`tests/test_transformer.py` (23 tests) covers `TransformerConfig` validation/presets (`tiny`/`micro`/`mini`/`small`/`medium`/`large`)/`align_vocab_size`, `ByteTokenizer` UTF-8/padding/streaming, warmup-cosine LR schedule, exact `log P` scoring, greedy/stochastic/prefix/UTF-8 sampling, brute-force-verified beam enumeration, streaming/OOM backoff, `stdout`/`stderr` & external merge-sort scoring, `--low-memory` & checkpoint retention, `train_crackstation_2x3060_mirrored_80pct.sh` syntax & CLI flag validation, mocked Keras 3 / TF 2.22 runtime (incl. Pascal `SM 6.1` → `float32`, honest Flash Attention check, `configure_keras_backend`), CLI & `run_params.txt` resume overrides, and isolated-subprocess TF2/Keras 3 integration tests for `build → fit → save → load`, cross-policy `bfloat16` reload (`float32`/`fp16`), on-GPU `tf.while_loop` sampler parity, **weight-sharing KV-cache parity** (`float32`/`bf16`/`fp16`, `prefix=""`/`"ab"`, `jit=False`/`True`, padded `vocab_size=264`), `micro`/`mini` presets, CRLF boundary `tf.data` filtering, `--steps-per-execution` exact step/checkpointing, sliced `ln_f`+`lm_head` + GPU batch scorer + async writer + ASCII fast path, and 2-replica `MirroredStrategy` training/gradient-accumulation parity/resume (executed when `tensorflow` and `keras` are installed; cleanly skipped otherwise).

## Ethical Use & Responsible Behavior

PassGAN is provided strictly for **authorized security auditing**, defensive password-strength evaluation, and academic research. Do **not** generate or test password candidates against accounts, systems, or data without explicit prior written permission from the rightful owner. Always comply with applicable laws, privacy rights, and organizational policies.

## Beta Testers & Reporting Bugs / Enhancements

Beta testers are warmly welcome across Python 3.11–3.14, single/multi-GPU NVIDIA rigs, CUDA 12/13 builds, and large multi-GB dictionaries.

- Report bugs, crashes, or feature requests via **[GitHub Issues](https://github.com/beta6/PassGAN/issues)**.
- Include the exact command used, OS / Python / TensorFlow / Keras / NumPy versions, GPU model(s) (`nvidia-smi`), and the relevant excerpt from `--log-file` (without real leaked passwords or credentials).

## Attribution and License

Released under the [MIT License](LICENSE).

- Original PassGAN paper by Briland Hitaj, Paolo Gasti, Giuseppe Ateniese, and Fernando Perez-Cruz ([arXiv:1709.00440](https://arxiv.org/abs/1709.00440)).
- PassGAN 3.0 replaces the legacy WGAN-GP backbone with a native Keras 3 / TensorFlow 2.22+ byte-level decoder-only Transformer.
