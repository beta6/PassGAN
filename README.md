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

For architecture rationale and alternative replacement models, see **[DISTRIBUTED_MODELS.md](DISTRIBUTED_MODELS.md)**. For performance and hyperparameter recipes (including **20 verified command-line examples**), see **[TUNING.md](TUNING.md)**.

## Architecture & Model Presets

Pure Keras 3 Functional model (`passgan_decoder_transformer`) using Pre-LN causal decoder blocks (`LayerNormalization(1e-5)` → `MultiHeadAttention(key_dim=d_model // n_heads, use_causal_mask=True, flash_attention=None)` → residual → `LayerNormalization` → 2-layer `Dense` FFN → residual), learned positional embeddings (`LearnedPositionEmbedding`), and a **`float32` `lm_head`** (`use_bias=False`) for numerically stable softmax/cross-entropy under `bf16`/`fp16`.

- Special tokens: `0..255` = raw UTF-8 bytes, `PAD=256`, `BOS=257`, `EOS=258` (`vocab_size=259`).
- Input length: `block_size = max_password_bytes + 1` (padded right with `PAD`, masked via `sample_weight`).

| Preset | Layers | `d_model` | Heads | `ff_dim` | Default `max_password_bytes` | Exact Params | Target Hardware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `tiny` | 2 | 128 | 4 | 512 | 32 | `467,328` | CPU / fast smoke tests |
| `small` | 8 | 512 | 8 | 2,048 | 64 | `25,518,592` | 1× 8 GB GPU (e.g., RTX 4060) |
| `medium` | 12 | 768 | 12 | 3,072 | 64 | `85,503,744` | 2×–4× GPUs (`MirroredStrategy`) |
| `large` | 16 | 1,024 | 16 | 4,096 | 64 | `202,138,624` | 4×–8× NVLink GPUs |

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

### 5. Two-Stage Transfer Learning & Distillation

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

## CLI Reference

### `transformer_train.py`

| Flag | Default | Description |
| --- | --- | --- |
| `-i`, `--training-data` | *(required unless resuming)* | Path to target password wordlist (one password per line) |
| `-o`, `--output-dir` | *(required)* | Output directory for `.keras` checkpoints, `transformer_config.json`, `run_params.txt`, and `training_state.json` |
| `--pretrain-samples` | `None` | Optional synthetic sample file streamed before `--training-data` for distillation |
| `--encoding` | `utf-8` | Input text encoding |
| `--truncate` | off | Truncate lines longer than `--max-password-bytes` instead of skipping them |
| `--preset` | `small` | Architecture preset: `tiny`, `small`, `medium`, or `large` |
| `--max-password-bytes` | preset (`32`/`64`) | Max password length in UTF-8 bytes (`block_size = max_password_bytes + 1`) |
| `--n-layers` | preset | Number of causal decoder blocks |
| `--d-model` | preset | Model hidden dimension (must be divisible by `--n-heads`) |
| `--n-heads` | preset | Number of attention heads |
| `--ff-dim` | preset | Feed-forward hidden dimension |
| `--dropout` | preset (`0.0`) | Dropout probability in `[0, 1)` |
| `--activation` | `gelu` | FFN activation: `gelu`, `silu`, or `relu` |
| `-b`, `--batch-size` | `256` | **Per-replica** batch size (`global_batch = batch_size × replicas`) |
| `--grad-accum-steps` | `1` | Accumulate gradients across N micro-batches (`effective_batch = global_batch × grad_accum_steps`) |
| `-n`, `--steps` | `50000` | Total optimizer steps |
| `-s`, `--save-every` | `2000` | Save `checkpoints/model_<step>.keras` and `checkpoints/latest.keras` every N steps |
| `--learning-rate` | `3e-4` | Peak AdamW learning rate (linear warmup + cosine decay) |
| `--weight-decay` | `0.01` | AdamW weight decay (biases, norm params, and embeddings excluded when supported) |
| `--warmup-steps` | `500` | Linear warmup steps |
| `--min-lr-ratio` | `0.1` | Cosine decay floor as a fraction of peak learning rate |
| `--clipnorm` | `1.0` | Global gradient clipping norm |
| `--shuffle-buffer` | `131072` | Bounded streaming reservoir shuffle buffer size in lines (`0` disables shuffling) |
| `--seed` | `None` | Optional random seed for reproducibility |
| `--strategy` | `auto` | `auto` (`MirroredStrategy` if >1 GPU), `gpu`, `cpu`, `mirrored`, or `multi-worker` |
| `--precision` | `auto` | `auto` (`bf16` on Ampere+/CUDA CC ≥ 8, `fp16` older GPU, `fp32` CPU), `bf16`, `fp16`, or `fp32` |
| `--cpu-threads` | auto | CPU threads for parallel C++ `tf.data` ingestion/tokenization (`private_threadpool_size`) and TF intra-op pool |
| `--inter-op-threads` | auto | TensorFlow inter-op parallelism thread pool size |
| `--no-flash-attention` | off | Disable global `keras.config.enable_flash_attention()` |
| `--no-xla` | off | Disable XLA JIT compilation (`jit_compile=False`) |
| `--init-from` | `None` | Initialize weights from an existing `.keras` model for stage-2 fine-tuning |
| `--resume` | off | Resume from `checkpoints/latest.keras` using saved `run_params.txt` and `transformer_config.json` |
| `--resume-from` | `None` | Resume from an explicit `.keras` checkpoint path |

### `transformer_sample.py`

| Flag | Default | Description |
| --- | --- | --- |
| `-m`, `--model` | *(required)* | Path to a trained `.keras` model file |
| `-c`, `--config` | auto-detected | Path to `transformer_config.json` (auto-located next to the model or its parent dir) |
| `-o`, `--output` | `gen_passwords.txt` | Output file path |
| `--append` | off | Append to `--output` instead of overwriting |
| `-n`, `--num-samples` | `100000` | Number of passwords to sample or enumerate |
| `-b`, `--batch-size` | `512` | Batch size for sampling or scoring |
| `--temperature` | `1.0` | Sampling temperature (`0.0` = deterministic greedy decoding) |
| `--top-k` | `None` | Restrict sampling to top `k` tokens at each step |
| `--top-p` | `None` | Nucleus sampling cumulative probability threshold in `(0, 1]` |
| `--prefix` | `""` | Optional conditioning prefix string |
| `--min-bytes` | `1` | Minimum generated password length in bytes before `EOS` is allowed |
| `--allow-invalid-utf8` | off | Emit replacement characters instead of skipping invalid UTF-8 byte sequences |
| `--seed` | `None` | Optional sampling seed |
| `--score-file` | `None` | Score candidates in a file by exact `log P(password)` (outputs `<log_prob>\t<password>`, sorted desc) |
| `--enumerate` | off | Beam-search ordered enumeration (outputs `<log_prob>\t<password>`, highest probability first) |
| `--beam-width` | `256` | Active hypotheses retained per position during `--enumerate` |
| `--precision` | `auto` | `auto`, `bf16`, `fp16`, or `fp32` |
| `--no-flash-attention` | off | Disable global Keras Flash Attention |
| `--no-xla` | off | Disable XLA JIT compilation for forward calls |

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

- **Multi-GPU (single host):** Use `--strategy mirrored` (or `--strategy auto` when >1 GPU is visible). Keras 3 + TensorFlow 2.22+ uses NCCL AllReduce across GPUs. Remember that **`--batch-size` is per replica** (`effective_batch = batch_size × num_gpus × grad_accum_steps`).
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

Tests use Python's standard `unittest` framework (**103 tests** across 10 modules under `tests/`):

```bash
python3 -m unittest discover -s tests -v
```

`tests/test_transformer.py` covers `TransformerConfig` validation/presets/exact parameter counts, `ByteTokenizer` UTF-8/padding/streaming, warmup-cosine LR schedule, exact `log P` scoring, greedy/stochastic/prefix/UTF-8 sampling, brute-force-verified beam enumeration, mocked Keras 3 / TF 2.22 runtime/strategy/serialization wiring, CLI & `run_params.txt` resume overrides, and an isolated-subprocess end-to-end Keras 3 `build → fit → save → load` integration test (executed when `tensorflow` and `keras` are installed; cleanly skipped otherwise).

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
