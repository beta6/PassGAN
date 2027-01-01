# PassGAN 3.0 Tuning Guide (Keras 3 / TensorFlow 2.22.1+ Byte-Transformer)

This guide covers how to maximize **training speed, multi-GPU scaling, memory efficiency, and guess-number recall** for the PassGAN 3.0 **Byte-Level Decoder-Only Transformer** (`transformer_train.py` and `transformer_sample.py`) on Python **3.11–3.14**.

> **Faster, better, and more effective than WGAN-GP:** PassGAN 3.0 replaces the fragile 11× critic/generator double-backprop loop with a single causal cross-entropy step, scales cleanly with `bf16` + Flash Attention + XLA + `MirroredStrategy`, and delivers exact `log P(password)` ordering. For the included model trained on the **710M-line AntiPublic wordlist (max length 12 chars)**, see **`antipublic12c_tf_small`**. For system/KV-cache design see **[ARCHITECTURE.md](ARCHITECTURE.md)**; for versioned changes see **[CHANGELOG.md](CHANGELOG.md)**; for bug root causes and test error logs see **[BUGFIXES.md](BUGFIXES.md)**.

---

## 1. Check Your Runtime First

Confirm TensorFlow `2.22.1+`, Keras `3.12.0+`, **NumPy `<2.6.0`** (avoids `tensorflow#131900`), and visible GPUs:

```bash
python3 -c "import tensorflow as tf, keras, numpy as np; print('TF', tf.__version__, 'Keras', keras.__version__, 'NumPy', np.__version__, 'GPUs', tf.config.list_physical_devices('GPU'))"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
```

---

## 2. The Biggest Speed Levers

### A. Match `--max-password-bytes` to Your Dictionary
Self-attention cost scales with `block_size²` (`block_size = max_password_bytes + 1`):

| `--max-password-bytes` | `block_size` | Relative Attention Size vs `64` | Typical Use Case |
| ---: | ---: | ---: | --- |
| `10` | `11` | **~35× smaller** | RockYou-style 10-char sets |
| `12` | `13` | **~25× smaller** | `antipublic12c` / 12-char corpora |
| `16` | `17` | **~15× smaller** | General password policies |
| `24`–`32` | `25`–`33` | **~4×–7× smaller** | Strong passwords & short passphrases |
| `64` | `65` | `1×` (baseline) | Long passphrases & arbitrary UTF-8 strings |

Lines exceeding `--max-password-bytes` are cleanly skipped unless you pass `--truncate`.

### B. Pick the Right Preset

| Preset | Params (`v=259` / `v=264`) | Best Hardware | Notes |
| --- | ---: | --- | --- |
| `tiny` | `467,328` / `468,608` | CPU / quick smoke test | Verifies pipeline in seconds |
| `micro` | `3,296,512` / `3,299,072` | 2–4 GB / older GPUs & fast CPU | Ideal for weak GPUs and 12–16 byte passwords |
| `mini` | `10,852,992` / `10,856,832` | 4–6 GB / modest GPUs | Strong quality/speed balance (`~2.3×` smaller than `small`) |
| `small` | `25,518,592` / `25,523,712` | 1× 8 GB GPU (e.g., RTX 4060) | High Tensor Core utilization with `bf16` |
| `medium` | `85,503,744` / `85,511,424` | 2×–4× GPUs (`MirroredStrategy`) | Compute-bound sweet spot for multi-GPU scaling |
| `large` | `202,138,624` / `202,148,864` | 4×–8× NVLink GPUs | Highest capacity for multi-billion-line corpora |

*(New `transformer_train.py` runs default to `--vocab-align 8`, padding `259` → `264` for Tensor Core alignment; pass `--vocab-align 1` for unpadded `259`. Existing `259`-vocab checkpoints remain fully compatible.)*

### C. Understand Effective Batch Size

In `transformer_train.py`, **`--batch-size` is per replica (per GPU)**:

$$\text{effective\_batch} = \text{batch\_size} \times \text{num\_gpus} \times \text{grad\_accum\_steps}$$

- Use larger `--batch-size` (`512`–`2048` on short `--max-password-bytes 12`) to saturate GPU SMs.
- Use `--grad-accum-steps` to reach a larger effective batch (`2048`–`8192`) **without extra VRAM** and to hide PCIe/LAN sync latency across GPUs/nodes.

### D. Precision, Flash Attention, and XLA

- **`--precision auto` (default):** Selects `mixed_bfloat16` on Ampere/Ada/Hopper GPUs (SM ≥ 8.0, e.g., RTX 30xx/40xx/A100/H100), `mixed_float16` on Volta/Turing (SM 7.x Tensor Cores), and **`float32`** on older Pascal/Maxwell GPUs (SM < 7.0, where FP16 is heavily throttled) or CPU. Final `lm_head` logits always stay `float32` for stability.
- **Flash Attention & JAX backend:** On Keras `3.16`'s **TensorFlow** backend, `keras.config.enable_flash_attention()` is a no-op (`is_flash_attention_enabled()` stays `None`, and forcing it raises `ValueError`); `configure_runtime()` now checks `is_flash_attention_enabled()` and reports `flash_attention=False` honestly with an info note. For real Flash Attention and native multi-GPU XLA fusion, install JAX (`pip install -U "jax[cuda12]"` or `"jax[cuda13]"`) and pass **`--backend jax`**.
- **XLA JIT & `--steps-per-execution`:** XLA (`jit_compile=True`) is enabled by default on single-device runs; under multi-replica TF strategies (`MirroredStrategy`, `MultiWorkerMirroredStrategy`), `transformer_train.py` automatically sets `jit_compile=False` (with an info log) and **clamps `--steps-per-execution` to `1`** (also enforced inside `compile_transformer()` to prevent Keras `3.16.0`/TF `2.22.1`'s `multi_step_on_iterator` `Placeholder` crash). On single-GPU runs, `--steps-per-execution` defaults to **`16`** (`1` on CPU/`--low-memory`) and auto-selects the largest divisor of `remaining_steps` (capped at `--save-every`).
- **Distributed gradient accumulation:** When `--grad-accum-steps > 1` under `MirroredStrategy` / multi-replica strategies, `compile_transformer()` automatically uses registered `DistributedAdamW` (avoiding Keras `3.16.0`'s `merge_call`-inside-`tf.cond` crash and reducing accumulated gradients **once per optimizer step** via `batch_reduce_to(ReduceOp.SUM)` to cut PCIe/LAN sync traffic). `tf.data` also sets `AutoShardPolicy.DATA` automatically so single-file wordlists shard cleanly across replicas.

### E. Streaming Low-RAM Input, Host CPU Threads & Utilization Expectations

`transformer_train.py` uses a **multi-threaded C++ `tf.data` pipeline** (`TextLineDataset` + vectorized `tf.io.decode_raw` byte encoding, zero Python GIL!) with a bounded shuffle buffer (`--shuffle-buffer`, default `131072` lines ≈ ~10–15 MiB RAM).

Pass `--cpu-threads` and `--inter-op-threads` directly to dedicate a private `tf.data` thread pool across your cores while the GPU runs 100% of model compute:

```bash
python3 transformer_train.py -i data/antipublic12c_shuf.txt -o antipublic12c_tf_small \
    --preset small --max-password-bytes 12 --batch-size 2048 \
    --strategy gpu --cpu-threads 20 --inter-op-threads 4 --precision bf16
```

**Why CPU and GPU are NOT both at 100%:**
- This is **normal**: the GPU executes 100% of the Transformer math, while CPU threads only feed data. A healthy GPU-bound run shows **~90–100% GPU and ~5–30% CPU** (check with `nvidia-smi -l 1`). If CPU hits 100% while GPU drops, the input pipeline is starving the GPU.
- **Current pipeline notes (to keep in mind when tuning):**
  1. Trailing `\r` stripping now runs **once vectorized per batch** inside `_encode_byte_batch_tf` (the redundant per-line regex map was eliminated; empty and CRLF-boundary lines are length-filtered safely with `tf.strings.substr`).
  2. Passing a **single file** still uses 1 `TextLineDataset` reader thread (`num_parallel_reads = min(len(paths), cpu_threads)`)—split huge single wordlists into shards if disk I/O ever becomes the bottleneck.
  3. On single-GPU runs, `--steps-per-execution` defaults to `16` (override with `32` or `64` for short `block_size=13` runs to amortize callback/dispatch overhead further); multi-replica TF strategies stay at `1` due to Keras `3.16`/TF `2.22`'s `multi_step_on_iterator` bug.

### F. Always Pre-Shuffle Sorted Dictionaries (Avoid All-Number Collapse!)

> **⚠️ Critical:** Large breach wordlists like `antipublic` are usually **ASCII-sorted** (symbols & digits `0–9` appear **millions of lines before** letters `a–z`). A streaming `--shuffle-buffer` (`131k`–`262k`) only mixes a sliding window, and `--resume` restarts `TextLineDataset` from **byte 0**—causing the model to train repeatedly on numbers and output **nearly all-digit passwords** even after 50k steps!

```bash
# Inspect top vs bottom of your wordlist
head -n 20 data/antipublic12c && echo "---" && tail -n 20 data/antipublic12c

# Shuffle once on disk before training
shuf data/antipublic12c -o data/antipublic12c_shuf.txt
```

### G. Tracking Convergence (`loss` and `bpb`)

Every progress log prints cross-entropy `loss` (nats/byte) and **`bpb`** (bits per byte = `loss / ln(2)`):
- Lower `bpb` means tighter probability modeling and higher hit rates during `--enumerate`.
- Use `--learning-rate 3e-4` for `small`, `2e-4` for `medium`, `1e-4`–`1.5e-4` for `large`, and `3e-5`–`5e-5` for stage-2 fine-tuning (`--init-from`).
- If `bpb` stops dropping on a small dataset (`< 500k` lines), add mild regularization (`--dropout 0.05` or `0.1`, `--weight-decay 0.05`).

---

## 3. Inference Tuning (`transformer_sample.py`)

> **GPU / multi-GPU beats lots of CPU cores — for both sampling and training:**
> - **Training:** Transformer attention and dense FFN layers are dense matrix multiplications that map onto GPU Tensor Cores (`bf16`/`fp16`). A single RTX 3060 far outpaces dozens of CPU threads, and 2+ GPUs scale further via `MirroredStrategy` (NCCL AllReduce). Host CPU threads only feed the C++ `tf.data` input pipeline (`--cpu-threads` should leave headroom for the OS and NCCL).
> - **Sampling:** `transformer_sample.py` now enables a **weight-sharing KV-cache autoregressive sampler** by default (`_make_keras_kv_batch_sampler`, fused QKV matmul, zero checkpoint format change; pass `--no-kv-cache` to disable for benchmarking), cutting decode FLOPs by **`~13×` at `max_password_bytes=12`** (`~33×` at `32`, `~65×` at `64`). Measured on CPU in `passgan3`: `tiny` `max_b=12` `B=128` sped up **`5.89×`** (`352 → 2,075 pw/s`, `jit=False`) / **`3.88×`** (`577 → 2,238 pw/s`, `jit=True`); `tiny` `max_b=32` `B=64` sped up **`8.72×`** (`63 → 553 pw/s`, `jit=False`) / **`5.13×`** (`135 → 693 pw/s`, `jit=True`); `micro` `max_b=12` `B=64` sped up **`8.45×`** (`71 → 597 pw/s`, `jit=False`) / **`5.23×`** (`156 → 815 pw/s`, `jit=True`). The fallback non-KV path still slices hidden states before `ln_f` + `lm_head` (`_build_pos_logits_runner`). Both paths run inside an XLA-compiled `@tf.function` `tf.while_loop`, overlap batch `N+1` generation with CPU decode/writes via a bounded 1-slot async queue, and write pure-ASCII rows as raw bytes. Exact scoring (`--score-file`) reduces `log P` on-GPU (`[B]` floats) and masks any aligned-vocab padding IDs (`>= 256` except `EOS`). Because `transformer_sample.py` uses **1 GPU per process**, launch **one process per GPU** (`CUDA_VISIBLE_DEVICES=0`, `1`, …) with distinct `--seed` values to scale sampling linearly across GPUs—and keep `--cpu-threads` modest (`4–16` per process).

**Full-speed generation checklist:**
- Keep **KV cache** (default on; pass `--no-kv-cache` only to debug/benchmark) and **XLA** enabled (do **not** pass `--low-memory` or `--no-xla` on GPUs — both scripts now warn when `--low-memory` is used with visible GPUs). Step 1 pauses briefly to compile, then every batch runs much faster.
- On older/weak GPUs (2–6 GB or Pascal/Maxwell), try `--preset micro` (`~3.3M`) or `--preset mini` (`~10.9M`) instead of `small`/`medium`, and let `--precision auto` keep `float32` on SM < 7.0.
- Use `--precision bf16` on Ampere/Ada/Hopper GPUs (RTX 30xx/40xx/A100/H100) or `--precision fp16` on older GPUs.
- Push `-b` up (`4096–8192` on `max_password_bytes=12`, 12 GB VRAM); OOM auto-halves `-b` safely if VRAM fills up.
- Omit `--top-p` when maximum raw throughput matters more than nucleus filtering (avoids per-step sorting over the vocabulary).
- Raise `--flush-every` (`4–8`) on large file dumps to avoid unnecessary flush syscalls.
- Run one process per GPU and concatenate shards afterward.

| Mode | When to Use | Key Knobs |
| --- | --- | --- |
| **Ordered Enumeration** (`--enumerate`) | Best crack rate per guess (highest `log P` first) | `--beam-width 256–2048`, `-n` candidate count |
| **Exact Scoring** (`--score-file`) | Rerank an existing wordlist / rule output by exact `log P` | `-b 512–2048` |
| **Sampling** (default) | Fast, diverse large dumps (`10M+` candidates) | `--temperature`, `--top-k`, `--top-p`, `--prefix`, `--min-bytes`, `--seed` |

- `--temperature 0.0`: deterministic greedy decoding.
- `--temperature 0.7–0.9 --top-p 0.95`: higher-probability realistic candidates.
- `--temperature 1.0–1.2`: broader exploration for long tails.
- `--prefix "Summer"`: generate targeted completions starting with a known prefix.
- Output format: plain text for sampling; `<log_prob>\t<password>` (descending) for `--enumerate` and `--score-file`.

**Decoding & post-processing cheat sheet:**

| Goal | Recommended Flags | Post-Processing |
| --- | --- | --- |
| Best hits in first 500k–1M guesses | `--enumerate -n 500000 --beam-width 1024 --min-bytes 6` | `cut -f2 enum.tsv > enum.txt` |
| Realistic 10M+ dictionary | `-n 10000000 -b 1024 --temperature 0.9 --top-p 0.95 --min-bytes 6` | `sort -u gen.txt > gen_unique.txt` |
| Broad tail exploration | `-n 50000000 -b 2048 --temperature 1.05 --top-p 0.98` | Deduplicate against known leaks |
| Rerank hashcat/rule candidates | `--score-file candidates.txt -b 1024` | `cut -f2 ranked.tsv > ranked.txt` |
| Targeted prefix / policy | `--prefix "Company" --temperature 0.85 --top-k 40` | Combine with `--append` across prefixes |

---

## 4. Troubleshooting

| Symptom | Fix |
| --- | --- |
| Generated passwords are nearly all numbers | Dictionary is likely ASCII-sorted (digits first) + `--resume` restarted at line 0. Run `shuf raw.txt -o shuf.txt` once and train/resume on the shuffled file; also verify with plain `--temperature 1.0` |
| CPU stays low while GPU runs | Normal for GPU-bound training (~90–100% GPU, 5–30% CPU). If GPU % is also low, raise `--batch-size` (`1024`–`4096` on `block_size=13`) |
| `AttributeError: 'builtin_function_or_method' object has no attribute '_tf_api_names'` on import | Pin NumPy below `2.6.0`: `pip install "numpy>=2.1.0,<2.6.0"` (`tensorflow#131900`) |
| GPU OOM during training | Halve `--batch-size` and double `--grad-accum-steps` (keeps same effective batch); or shorten `--max-password-bytes` |
| `NaN` / non-finite loss | Switch `--precision fp32` or `bf16` (if hardware supports it), lower `--learning-rate` by 2×, keep `--clipnorm 1.0` |
| Pre-Ampere GPU slow or errors with `bf16` | Use `--precision auto` (selects `fp16` on SM 7.x Volta/Turing, `fp32` on SM < 7.0 Pascal/Maxwell) |
| `flash_attention=False` logged on TensorFlow backend | Expected on Keras `3.16` TF backend (`is_flash_attention_enabled()` is `None`); install JAX and pass `--backend jax` for real Flash Attention |
| Modest/weak GPU sampling still slow | Confirm KV cache is active (do not pass `--no-kv-cache`), avoid `--low-memory` / `--no-xla` when VRAM allows, omit `--top-p` for max raw speed, or train a `micro`/`mini` preset |
| Slow startup / XLA compile pause | Expected on step 1 (compiles fused graph). Use `--no-xla` only for quick debug runs |
| `Sampling produced no valid UTF-8 candidates` | Model is untrained or `--temperature` is too high; train longer, lower `--temperature`, or pass `--allow-invalid-utf8` |
| Resuming multi-GPU checkpoint on 1 GPU | Works cleanly: pass `--resume --strategy gpu` and lower `--batch-size` / raise `--grad-accum-steps` if VRAM is tighter |
| `MultiWorkerMirroredStrategy` hangs | Verify `TF_CONFIG` host/port/index match on every worker and firewall allows the port |
| `MirroredStrategy` `'merge_call' called while defining a new graph` with `--grad-accum-steps > 1` | Handled automatically by `DistributedAdamW` in `transformer_model.py` (do not pass `global_clipnorm`; use `--clipnorm`) |
| `MirroredStrategy` `while/cond/Placeholder_*` `InvalidArgumentError` | Caused by `steps_per_execution > 1` inside Keras `3.16`/TF `2.22` `multi_step_on_iterator`; now automatically clamped to `1` in `transformer_train.py`, `compile_transformer()`, and `train_crackstation_2x3060_mirrored_80pct.sh` |
| `AddV2` `float32` vs `bfloat16` mismatch reloading a `bf16` checkpoint | Handled automatically by sublayer `dtype_policy` propagation and residual dtype matching in `transformer_model.py` |

---

## 5. Low-Resource Defaults Summary (`--low-memory`) & Power/Thermal Limits (80%–90%)

### Power & Thermal Safety (80%–90% GPU & CPU Cap)

To prevent overheating, PSU spikes, or thermal throttling during long training or 100M sampling runs:

- **NVIDIA GPU power cap (persists until reboot; RTX 3060 12 GB default TDP is `170 W`):**
  ```bash
  # Check exact min / default / max watts for your cards first:
  nvidia-smi --query-gpu=index,name,power.default_limit,power.min_limit,power.max_limit --format=csv

  # 85% of 170 W = 145 W (use 136 W for 80%, 153 W for 90%):
  sudo nvidia-smi -i 0,1 -pm 1
  sudo nvidia-smi -i 0,1 -pl 145

  # Monitor temperatures and draw (aim to stay under ~78-80 C):
  nvidia-smi --query-gpu=index,temperature.gpu,power.draw,utilization.gpu --format=csv -l 2

  # Restore factory default when done:
  sudo nvidia-smi -i 0,1 -pl 170
  ```
- **CPU power/thread cap (on a 38-thread host):**
  - Use `--cpu-threads 30` (~79%) to `32` (~84%) and `--inter-op-threads 3` for training, or `14` per sampling worker (`28` total across 2 GPUs).
  - Match BLAS thread pools so OpenMP doesn't spin extra cores: `export OMP_NUM_THREADS=30 MKL_NUM_THREADS=30 OPENBLAS_NUM_THREADS=30`.
  - Optional hard OS-level cap via Linux cgroups (`85%` of 38 threads ≈ `3230%`): `systemd-run --user --scope -p CPUQuota=3230% <command>`.
- **Script support:** [run_antipublic_100m_and_crackstation.sh](run_antipublic_100m_and_crackstation.sh) defaults to `CPU_THREADS=30`, `INTER_OP_THREADS=3`, sets matching `OMP`/`MKL`/`OPENBLAS` vars, and computes/prints the `85%` `nvidia-smi -pl` command (`GPU_POWER_PCT=85`; pass `APPLY_GPU_POWER_LIMIT=1` with root/`sudo -n` to apply automatically). [train_crackstation_2x3060_mirrored_80pct.sh](train_crackstation_2x3060_mirrored_80pct.sh) targets already-shuffled `data/crackstation.txt` on 2× RTX 3060 (`mini`, `max_password_bytes=12`, `vocab_align=8`, `batch_size=2048`/GPU, `grad_accum=1`, `steps=100000`, `save_every=5000`, `keep_checkpoints=3`, auto-resume, direct conda `passgan3` Python binary, `CPU_THREADS=30`), skips redundant calls if already at `136 W`, applies `80%` (`136 W`) via `sudo -n` or interactive `/dev/tty` `sudo` (`STRICT_POWER_LIMIT=0` warns and continues if `sudo` fails; set `=1` to abort), and guards `[N/A]` `nvidia-smi` limits and driver error output.

### `--low-memory` Defaults Summary

`--low-memory` leaves model architectures and checkpoints untouched; any explicit CLI flag still overrides its default:

| Script | `--low-memory` Defaults |
| --- | --- |
| `transformer_train.py` | `batch_size=32`, `grad_accum_steps=8` (keeps `256` effective batch), `shuffle_buffer=8192`, `prefetch_buffer=1`, `keep_checkpoints=2`, `cpu_threads=min(4, cores)`, `inter_op_threads=2`, `no_xla=True` |
| `transformer_sample.py` | `batch_size=64`, `beam_width=64`, `sort_chunk_size=25000`, `cpu_threads=min(4, cores)`, `inter_op_threads=2`, `no_xla=True` (plus automatic OOM batch halving & streaming output) |
| `sample.py` (legacy) | `batch_size=16`, `flush_every=10`, `cpu_threads=min(4, cores)`, `inter_op_threads=2` |

---

## 6. 34 Optimized & Commented Command-Line Examples

Every flag below is verified against `transformer_train.py`, `transformer_sample.py`, `sample.py`, and `data/clean.py`.

### 1. RTX 4060 (8 GB) — AntiPublic 12-Char Optimal Training (Shuffled!)
```bash
# Run `shuf data/antipublic12c -o data/antipublic12c_shuf.txt` once first!
# block_size=13 (25x smaller attention vs 64); effective batch = 1024 * 1 * 2 = 2048.
python3 transformer_train.py \
    -i data/antipublic12c_shuf.txt -o antipublic12c_tf_small \
    --preset small --max-password-bytes 12 \
    --batch-size 1024 --grad-accum-steps 2 \
    --steps 100000 --save-every 5000 \
    --learning-rate 3e-4 --warmup-steps 1000 --weight-decay 0.01 \
    --shuffle-buffer 262144 --strategy gpu --precision bf16 \
    --cpu-threads 20 --inter-op-threads 4 \
    --log-file logs/antipublic_small.log
```

### 2. Multi-GPU Server (2×–4× GPUs) — `medium` (~85.5M Params) Training
```bash
# --batch-size is per GPU: on 2 GPUs, effective batch = 1024 * 2 * 2 = 4096.
python3 transformer_train.py \
    -i data/antipublic12c_shuf.txt -o antipublic12c_tf_med \
    --preset medium --max-password-bytes 12 \
    --batch-size 1024 --grad-accum-steps 2 \
    --steps 100000 --save-every 5000 \
    --learning-rate 2e-4 --warmup-steps 1000 --weight-decay 0.01 \
    --shuffle-buffer 262144 --strategy mirrored --precision bf16 \
    --cpu-threads 20 --inter-op-threads 4 \
    --log-file logs/antipublic_med.log
```

### 3. 4×–8× NVLink GPUs — `large` (~202M Params) Full-Scale Training
```bash
# For billion-line corpora where large capacity pays off; grad accum smooths updates.
python3 transformer_train.py \
    -i data/mega_wordlist.txt -o out_tf_large \
    --preset large --max-password-bytes 16 \
    --batch-size 512 --grad-accum-steps 4 \
    --steps 200000 --save-every 5000 \
    --learning-rate 1.5e-4 --warmup-steps 2000 --weight-decay 0.01 \
    --shuffle-buffer 524288 --strategy mirrored --precision bf16 \
    --log-file logs/train_large.log
```

### 4. Resume Interrupted Run on 1 Powerful GPU + 20 Multi-Threaded CPU Input Threads
```bash
# Reloads transformer_config.json, run_params.txt, and checkpoints/latest.keras automatically.
# Parallel C++ tf.data uses 20 threads while GPU handles 100% of Transformer compute.
python3 transformer_train.py \
    -o antipublic12c_tf_med --resume \
    --strategy gpu --cpu-threads 20 --inter-op-threads 4 \
    --precision bf16 --steps 200000 \
    --log-file logs/antipublic_resume.log
```

### 5. Resume from a Specific Historical Checkpoint
```bash
# Useful if a later checkpoint overfit or hit a spike in loss/bpb.
python3 transformer_train.py \
    -o antipublic12c_tf_small \
    --resume-from antipublic12c_tf_small/checkpoints/model_50000.keras \
    --learning-rate 1e-4 --steps 120000 \
    --log-file logs/resume_50k.log
```

### 6. Fast Smoke Test on CPU (`tiny`, ~467k Params)
```bash
# Validates data path, checkpoints, and inference in seconds without a GPU.
python3 transformer_train.py \
    -i data/train.txt -o /tmp/tf_smoke \
    --preset tiny --max-password-bytes 12 \
    --batch-size 32 --steps 50 --save-every 25 \
    --strategy cpu --precision fp32 --no-xla
```

### 7. Small Dictionary (100k Lines) — Regularized Against Overfitting
```bash
# Mild dropout + higher weight decay prevent memorizing a 100k wordlist.
python3 transformer_train.py \
    -i data/train_100k.txt -o out_100k_reg \
    --preset small --max-password-bytes 12 --dropout 0.1 \
    --batch-size 256 --steps 15000 --save-every 2500 \
    --learning-rate 2e-4 --warmup-steps 500 --weight-decay 0.05 \
    --strategy gpu --precision auto --log-file logs/train_100k.log
```

### 8. RockYou (10-Char Classic Length)
```bash
# Ultra-fast block_size=11 for 10-byte passwords (~35x smaller attention than 64).
python3 transformer_train.py \
    -i data/rockyou-train.txt -o out_rockyou10 \
    --preset small --max-password-bytes 10 \
    --batch-size 1024 --steps 80000 --save-every 5000 \
    --learning-rate 3e-4 --warmup-steps 1000 \
    --strategy gpu --precision auto --log-file logs/rockyou10.log
```

### 9. Long Passwords & Multi-Word Passphrases (Up to 32 UTF-8 Bytes)
```bash
# Lower batch-size + grad-accum keeps VRAM safe at longer sequence length.
python3 transformer_train.py \
    -i data/passphrases.txt -o out_phrases32 \
    --preset small --max-password-bytes 32 \
    --batch-size 256 --grad-accum-steps 4 \
    --steps 100000 --save-every 5000 \
    --learning-rate 3e-4 --warmup-steps 1000 \
    --strategy auto --precision auto --log-file logs/phrases32.log
```

### 10. Pre-Ampere GPU (RTX 20xx / T4 / V100) — FP16 Mixed Precision
```bash
# Uses mixed_float16 instead of bf16; Flash Attention auto-selects when eligible.
python3 transformer_train.py \
    -i data/train.txt -o out_fp16 \
    --preset small --max-password-bytes 12 \
    --batch-size 512 --grad-accum-steps 2 \
    --steps 80000 --save-every 5000 \
    --strategy gpu --precision fp16 --log-file logs/train_fp16.log
```

### 11. Low-VRAM Laptop GPU (4 GB) — Tight Memory Footprint
```bash
# Small per-step batch + high grad accumulation = large effective batch in <4 GB VRAM.
python3 transformer_train.py \
    -i data/train.txt -o out_laptop \
    --preset small --max-password-bytes 12 \
    --batch-size 128 --grad-accum-steps 8 \
    --steps 60000 --save-every 5000 \
    --shuffle-buffer 65536 --strategy gpu --precision auto \
    --log-file logs/train_laptop.log
```

### 12. Two-Stage Transfer Learning — Mix Legacy PassGAN Samples + Real Data
```bash
# Pre-streams synthetic PassGAN samples before real target passwords in one run.
python3 transformer_train.py \
    -i data/real_target.txt --pretrain-samples passgan_samples.txt \
    -o out_distilled --preset small --max-password-bytes 12 \
    --batch-size 1024 --steps 80000 --save-every 5000 \
    --strategy gpu --precision auto --log-file logs/distill.log
```

### 13. Stage-2 Fine-Tuning from an Existing `.keras` Checkpoint
```bash
# Lower learning rate adapts a broad AntiPublic model to a niche corporate/domain wordlist.
python3 transformer_train.py \
    -i data/target_domain.txt \
    --init-from antipublic12c_tf_med/checkpoints/latest.keras \
    -o out_finetuned --dropout 0.05 \
    --batch-size 512 --grad-accum-steps 2 \
    --steps 15000 --save-every 2500 \
    --learning-rate 5e-5 --warmup-steps 200 --min-lr-ratio 0.05 \
    --strategy gpu --precision bf16 --log-file logs/finetune.log
```

### 14. Custom SwiGLU-Adjacent Architecture (`silu`, 6 Layers, 384 Dim)
```bash
# Overrides preset fields for an ultra-fast ~10.8M-param middle ground between tiny and small.
python3 transformer_train.py \
    -i data/train.txt -o out_custom_silu \
    --preset small --max-password-bytes 12 \
    --n-layers 6 --d-model 384 --n-heads 6 --ff-dim 1536 --activation silu \
    --batch-size 1024 --steps 80000 --save-every 5000 \
    --strategy gpu --precision bf16 --log-file logs/custom_silu.log
```

### 15. Multi-Node LAN Training (`MultiWorkerMirroredStrategy`)
```bash
# Run on each node with its matching task index; high grad-accum reduces Ethernet sync frequency.
export TF_CONFIG='{"cluster":{"worker":["10.0.0.10:12345","10.0.0.11:12345"]},"task":{"type":"worker","index":0}}'
python3 transformer_train.py \
    -i data/mega_wordlist.txt -o out_lan_tf \
    --preset medium --max-password-bytes 12 \
    --batch-size 512 --grad-accum-steps 8 \
    --steps 100000 --save-every 5000 \
    --learning-rate 2e-4 --warmup-steps 1500 \
    --strategy multi-worker --precision bf16 \
    --log-file logs/lan_worker0.log
```

### 16. Clean & Prepare Raw Wordlist Keeping Spaces (Passphrases)
```bash
# Optional ASCII pre-filter; ByteTokenizer also accepts raw UTF-8 directly without cleaning.
python3 data/clean.py raw_dump.txt data/passphrases_clean.txt \
    --max-length 24 --allow-spaces --log-file logs/clean.log
```

### 17. High-Recall Ordered Beam Enumeration (Highest Probability First)
```bash
# Outputs "<log_prob>\t<password>" ordered strictly by descending exact model probability.
python3 transformer_sample.py \
    -m antipublic12c_tf_med/checkpoints/latest.keras \
    --enumerate -n 500000 --beam-width 1024 --min-bytes 6 \
    -o enum_top500k.tsv --log-file logs/enum.log
```

### 18. Fast Large-Scale Diverse Sampling (10M Candidates, Reproducible)
```bash
# Nucleus (top-p) sampling avoids low-probability junk while keeping strong diversity.
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 10000000 -b 1024 --temperature 0.95 --top-p 0.95 --min-bytes 6 --seed 42 \
    -o gen_10m.txt --log-file logs/sample_10m.log
```

### 19. Targeted Prefix-Conditioned Generation (Append Mode)
```bash
# Generate candidates starting with a known company/seasonal prefix and append to an output file.
python3 transformer_sample.py \
    -m antipublic12c_tf_med/checkpoints/latest.keras \
    -n 50000 -b 512 --prefix "Winter" --temperature 0.85 --top-k 40 --append \
    -o targeted_candidates.txt --log-file logs/targeted.log
```

### 20. Exact Log-Probability Scoring & Reranking of an Existing Wordlist
```bash
# Ranks rule/mask/wordlist candidates by exact log P(password) before running hash cracking.
python3 transformer_sample.py \
    -m antipublic12c_tf_med/checkpoints/latest.keras \
    --score-file candidates.txt -b 1024 \
    -o candidates_ranked.tsv --log-file logs/score.log
```

### 21. Low-Resource Sampling to File (CPU-Only, Safe on Tight RAM/VRAM)
```bash
# --device cpu hides GPUs so small VRAM cards never OOM on weights.
# Streaming output uses O(batch_size) RAM and auto-halves batch size on OOM.
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 100000 --low-memory --device cpu --cpu-threads 4 \
    --no-flash-attention -o pass.txt --log-file logs/sample_low_cpu.log
```

### 22. Low-Resource Streaming Sampling to `stdout` / `stderr`
```bash
# --stdout writes candidates strictly to stdout and moves status logs to stderr.
# Pipe directly into a compressor or consumer with O(batch_size) RAM and clean BrokenPipeError exit (0).
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 1000000 --low-memory --stdout --flush-every 1 | gzip > gen_1m.txt.gz

# Or send candidates strictly to stderr (logs move to stdout):
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 1000 --low-memory --stderr
```

### 23. Low-Resource Unsorted Streaming Scoring & Disk-Backed External Sort
```bash
# Zero temp files and O(batch_size) RAM when input ordering is acceptable:
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    --score-file candidates.txt --no-sort --low-memory --stdout

# Or keep exact descending log P order on huge files using bounded external merge sort:
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    --score-file candidates.txt --low-memory --sort-chunk-size 25000 \
    -o candidates_ranked_low.tsv --log-file logs/score_low.log
```

### 24. Low-Resource Ordered Enumeration (Chunked Beam Evaluation)
```bash
# --low-memory sets beam_width=64 & batch_size=64; active beam is evaluated in chunks so peak RAM stays flat.
python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    --enumerate -n 50000 --low-memory --min-bytes 6 \
    -o enum_low_50k.tsv --log-file logs/enum_low.log
```

### 25. Best Command Line: Low Resources + Powerful Training (High Effective Batch, Tiny Host RAM/Disk)
```bash
# Run `shuf data/antipublic12c -o data/antipublic12c_shuf.txt` once first!
# Keeps high GPU throughput (bf16 + Flash Attention + effective batch = 256 * 1 * 8 = 2048)
# while capping host RAM (shuffle=16384, prefetch=1, cpu_threads=4), avoiding XLA scratch
# spikes (--no-xla via --low-memory), and keeping only the 2 newest atomic/hard-linked checkpoints.
python3 transformer_train.py \
    -i data/antipublic12c_shuf.txt -o antipublic12c_tf_small_low \
    --preset small --max-password-bytes 12 --low-memory \
    --batch-size 256 --grad-accum-steps 8 \
    --shuffle-buffer 16384 --prefetch-buffer 1 --keep-checkpoints 2 \
    --steps 100000 --save-every 5000 \
    --learning-rate 3e-4 --warmup-steps 1000 --weight-decay 0.01 \
    --strategy gpu --precision bf16 --cpu-threads 4 --inter-op-threads 2 \
    --log-file logs/train_powerful_lowmem.log

# Multi-GPU variant (e.g., 2x GPUs): --strategy mirrored gives effective batch = 256 * 2 * 4 = 2048.
# Replace `--batch-size 256 --grad-accum-steps 8 --strategy gpu` with:
#   `--batch-size 256 --grad-accum-steps 4 --strategy mirrored --learning-rate 2e-4`
# For ultra-tight host RAM, drop to `--shuffle-buffer 2048 --prefetch-buffer 0 --keep-checkpoints 1`.
# If VRAM still hits OOM, halve `--batch-size` and double `--grad-accum-steps` (e.g., 128 x 16).
```

### 26. Legacy WGAN-GP Low-Resource Sampling (`sample.py --low-memory`)
```bash
# Sets batch_size=16, flush_every=10 (vs 1000), and caps CPU threads without changing models.py.
python3 sample.py \
    -i pretrained -c pretrained/checkpoints/195000.ckpt \
    --low-memory -n 100000 -o samples_low.txt --log-file logs/legacy_sample_low.log
```

### 27. 2× NVIDIA RTX 3060 (12 GB Each) + 38 CPU Threads / 40 GB RAM — `medium` Training
```bash
# Optional 85% GPU power cap first (RTX 3060 TDP 170 W -> 145 W; 136 W = 80%, 153 W = 90%):
#   sudo nvidia-smi -i 0,1 -pm 1 && sudo nvidia-smi -i 0,1 -pl 145
# RTX 3060 (Ampere CC 8.6) natively accelerates bf16 + Flash Attention + XLA.
# 30 of 38 threads (~79%) feed C++ tf.data (keeps CPU cool with headroom for NCCL/OS).
# --batch-size is per GPU: effective_batch = 1024 * 2 * 2 = 4096 (fits comfortably in 12 GB/GPU).
# shuffle=524288 (~50 MiB) + prefetch=4 stay tiny inside 40 GB RAM.
OMP_NUM_THREADS=30 MKL_NUM_THREADS=30 OPENBLAS_NUM_THREADS=30 \
python3 transformer_train.py \
    -i data/antipublic12c_shuf.txt -o out_rtx3060x2_med \
    --preset medium --max-password-bytes 12 \
    --batch-size 1024 --grad-accum-steps 2 \
    --steps 100000 --save-every 5000 --keep-checkpoints 3 \
    --learning-rate 2e-4 --warmup-steps 1000 --weight-decay 0.01 \
    --shuffle-buffer 524288 --prefetch-buffer 4 \
    --strategy mirrored --precision bf16 \
    --cpu-threads 30 --inter-op-threads 3 \
    --log-file logs/rtx3060x2_med.log

# For `small` (~25.5M params, max_password_bytes=12) on 2x RTX 3060 12 GB:
#   use `--preset small --batch-size 2048 --grad-accum-steps 1 --learning-rate 3e-4` (effective=4096).
```

### 28. 2× NVIDIA RTX 3060 (12 GB Each) — Streaming 100M Sampling (1-GPU & Parallel 2-GPU)
```bash
# Single RTX 3060 streaming directly to disk in O(batch_size) RAM (~1 GB output file):
CUDA_VISIBLE_DEVICES=0 python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 100000000 -b 4096 --flush-every 4 \
    --temperature 0.95 --top-p 0.95 --min-bytes 6 --seed 42 \
    --precision bf16 --cpu-threads 16 --inter-op-threads 2 \
    -o outputs/antipublic_gen_100m.txt --log-file logs/sample_100m.log

# Parallel 2x RTX 3060 split (transformer_sample.py uses 1 GPU per process -> ~2x throughput):
CUDA_VISIBLE_DEVICES=0 python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 50000000 -b 4096 --flush-every 4 \
    --temperature 0.95 --top-p 0.95 --min-bytes 6 --seed 101 \
    --precision bf16 --cpu-threads 16 --inter-op-threads 2 \
    -o outputs/part0.txt --log-file logs/sample_100m_gpu0.log &
CUDA_VISIBLE_DEVICES=1 python3 transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 50000000 -b 4096 --flush-every 4 \
    --temperature 0.95 --top-p 0.95 --min-bytes 6 --seed 202 \
    --precision bf16 --cpu-threads 16 --inter-op-threads 2 \
    -o outputs/part1.txt --log-file logs/sample_100m_gpu1.log &
wait
cat outputs/part0.txt outputs/part1.txt > outputs/antipublic_gen_100m.txt
rm -f outputs/part0.txt outputs/part1.txt
```

### 29. Best Benchmark Command — 1× RTX 3060 12 GB (`--steps 500`)
```bash
# Compares single-GPU throughput cleanly (effective_batch = 2048 * 1 * 2 = 4096, ~79% CPU cap).
OMP_NUM_THREADS=30 MKL_NUM_THREADS=30 OPENBLAS_NUM_THREADS=30 \
CUDA_VISIBLE_DEVICES=0 python3 transformer_train.py \
    -i data/antipublic12c_shuf.txt -o /tmp/bench_1gpu \
    --preset small --max-password-bytes 12 \
    --batch-size 2048 --grad-accum-steps 2 \
    --steps 500 --save-every 500 --keep-checkpoints 1 \
    --shuffle-buffer 262144 --prefetch-buffer 4 \
    --strategy gpu --precision bf16 \
    --cpu-threads 30 --inter-op-threads 3 \
    --log-file logs/bench_1gpu.log
```

### 30. Best Benchmark Command — 2× RTX 3060 12 GB (`--steps 500`)
```bash
# Matches Example 29's effective_batch = 2048 * 2 * 1 = 4096 for an apples-to-apples scaling test.
OMP_NUM_THREADS=30 MKL_NUM_THREADS=30 OPENBLAS_NUM_THREADS=30 \
python3 transformer_train.py \
    -i data/antipublic12c_shuf.txt -o /tmp/bench_2gpu \
    --preset small --max-password-bytes 12 \
    --batch-size 2048 --grad-accum-steps 1 \
    --steps 500 --save-every 500 --keep-checkpoints 1 \
    --shuffle-buffer 262144 --prefetch-buffer 4 \
    --strategy mirrored --precision bf16 \
    --cpu-threads 30 --inter-op-threads 3 \
    --log-file logs/bench_2gpu.log
```

### 31. Best Benchmark Command — 38 CPU Threads / 40 GB RAM (CPU-Only, ~84% Cap, `--steps 50`)
```bash
# --strategy cpu hides GPUs; fp32 + --no-xla gives fastest reliable startup on CPU.
# Caps at 32/38 threads (~84%) to avoid thermal/power saturation.
OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 \
python3 transformer_train.py \
    -i data/antipublic12c_shuf.txt -o /tmp/bench_cpu32 \
    --preset small --max-password-bytes 12 \
    --batch-size 64 --grad-accum-steps 4 \
    --steps 50 --save-every 50 --keep-checkpoints 1 \
    --shuffle-buffer 131072 --prefetch-buffer 2 \
    --strategy cpu --precision fp32 --no-xla \
    --cpu-threads 32 --inter-op-threads 3 \
    --log-file logs/bench_cpu32.log
```

### 32. Full-Speed 100M Generation — 2× RTX 3060 12 GB (Balanced Quality, `--top-p 0.95`)
```bash
# Optional 85% GPU power cap first (RTX 3060 TDP 170 W -> 145 W):
#   sudo nvidia-smi -i 0,1 -pm 1 && sudo nvidia-smi -i 0,1 -pl 145
# Runs 1 process per GPU (50M + 50M in parallel) so both RTX 3060s stay saturated.
# Uses on-GPU tf.while_loop + XLA (do NOT pass --low-memory or --no-xla) + native bf16.
# Each process only prints gpus=1; verify both GPUs are active with `nvidia-smi -l 1`.
# CPU threads capped at 14/process (28 total ≈ 74% of 38 threads) since CPU only decodes/writes.
mkdir -p outputs logs

OMP_NUM_THREADS=14 MKL_NUM_THREADS=14 OPENBLAS_NUM_THREADS=14 \
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n passgan3 python transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 50000000 -b 4096 --flush-every 4 \
    --temperature 0.95 --top-p 0.95 --min-bytes 6 --seed 101 \
    --precision bf16 --cpu-threads 14 --inter-op-threads 2 \
    -o outputs/part0.txt --log-file logs/sample_gpu0.log &

OMP_NUM_THREADS=14 MKL_NUM_THREADS=14 OPENBLAS_NUM_THREADS=14 \
CUDA_VISIBLE_DEVICES=1 conda run --no-capture-output -n passgan3 python transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 50000000 -b 4096 --flush-every 4 \
    --temperature 0.95 --top-p 0.95 --min-bytes 6 --seed 202 \
    --precision bf16 --cpu-threads 14 --inter-op-threads 2 \
    -o outputs/part1.txt --log-file logs/sample_gpu1.log &

wait
cat outputs/part0.txt outputs/part1.txt > outputs/antipublic_gen_100m.txt
rm -f outputs/part0.txt outputs/part1.txt
```

### 33. Maximum Raw Speed 100M Generation — 2× RTX 3060 12 GB (No `--top-p`, Batch `8192`)
```bash
# Omits --top-p to skip per-step vocabulary sorting, doubles batch to 8192 (auto-halves on OOM),
# and flushes every 8 batches to minimize disk sync overhead during a 100M dump.
mkdir -p outputs logs

OMP_NUM_THREADS=14 MKL_NUM_THREADS=14 OPENBLAS_NUM_THREADS=14 \
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n passgan3 python transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 50000000 -b 8192 --flush-every 8 \
    --temperature 0.95 --min-bytes 6 --seed 101 \
    --precision bf16 --cpu-threads 14 --inter-op-threads 2 \
    -o outputs/part0.txt --log-file logs/sample_fast_gpu0.log &

OMP_NUM_THREADS=14 MKL_NUM_THREADS=14 OPENBLAS_NUM_THREADS=14 \
CUDA_VISIBLE_DEVICES=1 conda run --no-capture-output -n passgan3 python transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 50000000 -b 8192 --flush-every 8 \
    --temperature 0.95 --min-bytes 6 --seed 202 \
    --precision bf16 --cpu-threads 14 --inter-op-threads 2 \
    -o outputs/part1.txt --log-file logs/sample_fast_gpu1.log &

wait
cat outputs/part0.txt outputs/part1.txt > outputs/antipublic_gen_100m.txt
rm -f outputs/part0.txt outputs/part1.txt
```

### 34. Single RTX 3060 — Quick Speed Test (`100k`) & Full-Speed `stdout` Stream
```bash
# Quick 100k speed check (expect a short pause on batch 1 for XLA compilation):
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n passgan3 python transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 100000 -b 4096 --flush-every 4 \
    --temperature 0.95 --top-p 0.95 --min-bytes 6 --seed 42 \
    --precision bf16 --cpu-threads 14 --inter-op-threads 2 \
    -o outputs/test_100k.txt

# Stream 10M candidates directly to stdout (status logs move automatically to stderr):
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n passgan3 python transformer_sample.py \
    -m antipublic12c_tf_small/checkpoints/latest.keras \
    -n 10000000 -b 4096 --temperature 0.95 --top-p 0.95 --min-bytes 6 \
    --precision bf16 --stdout
```

*(Quick automation scripts: see **[run_antipublic_100m_and_crackstation.sh](run_antipublic_100m_and_crackstation.sh)** for 100M AntiPublic sampling + CrackStation human-only download/shuffle/train, and **[train_crackstation_2x3060_mirrored_80pct.sh](train_crackstation_2x3060_mirrored_80pct.sh)** for dedicated 2× RTX 3060 `MirroredStrategy` training of already-shuffled `data/crackstation.txt` at 80% / `136 W` GPU power with auto-resume.)*
