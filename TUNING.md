# PassGAN 3.0 Tuning Guide (Keras 3 / TensorFlow 2.22.1+ Byte-Transformer)

This guide covers how to maximize **training speed, multi-GPU scaling, memory efficiency, and guess-number recall** for the PassGAN 3.0 **Byte-Level Decoder-Only Transformer** (`transformer_train.py` and `transformer_sample.py`) on Python **3.11–3.14**.

> **Faster, better, and more effective than WGAN-GP:** PassGAN 3.0 replaces the fragile 11× critic/generator double-backprop loop with a single causal cross-entropy step, scales cleanly with `bf16` + Flash Attention + XLA + `MirroredStrategy`, and delivers exact `log P(password)` ordering. For the included model trained on the **710M-line AntiPublic wordlist (max length 12 chars)**, see **`antipublic12c_tf_small`**.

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

| Preset | Exact Params | Best Hardware | Notes |
| --- | ---: | --- | --- |
| `tiny` | `467,328` | CPU / quick smoke test | Verifies pipeline in seconds |
| `small` | `25,518,592` | 1× 8 GB GPU (e.g., RTX 4060) | High Tensor Core utilization with `bf16` |
| `medium` | `85,503,744` | 2×–4× GPUs (`MirroredStrategy`) | Compute-bound sweet spot for multi-GPU scaling |
| `large` | `202,138,624` | 4×–8× NVLink GPUs | Highest capacity for multi-billion-line corpora |

### C. Understand Effective Batch Size

In `transformer_train.py`, **`--batch-size` is per replica (per GPU)**:

$$\text{effective\_batch} = \text{batch\_size} \times \text{num\_gpus} \times \text{grad\_accum\_steps}$$

- Use larger `--batch-size` (`512`–`2048` on short `--max-password-bytes 12`) to saturate GPU SMs.
- Use `--grad-accum-steps` to reach a larger effective batch (`2048`–`8192`) **without extra VRAM** and to hide PCIe/LAN sync latency across GPUs/nodes.

### D. Precision, Flash Attention, and XLA

- **`--precision auto` (default):** Selects `mixed_bfloat16` on Ampere/Ada/Hopper GPUs (compute capability ≥ 8.0, e.g., RTX 30xx/40xx/A100/H100), `mixed_float16` on older GPUs (Turing/Volta), and `float32` on CPU. Final `lm_head` logits always stay `float32` for stability.
- **Flash Attention:** Enabled globally by default via `keras.config.enable_flash_attention()` (automatically used when precision/hardware/`dropout=0.0` qualify). Disable with `--no-flash-attention` only to debug.
- **XLA JIT:** Enabled by default (`jit_compile=True`). Pass `--no-xla` only if you hit a compiler issue or want faster startup on tiny smoke tests.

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
- **Current known pipeline limits (to keep in mind when tuning):**
  1. Passing a **single file** uses 1 `TextLineDataset` reader thread (`num_parallel_reads = min(len(paths), cpu_threads)`), while CRLF stripping and batch encoding fan out across all `--cpu-threads`.
  2. `regex_replace` and byte-length `filter` currently run per line before `.batch()`.
  3. Keras `steps_per_execution` defaults to `1`, so very small batches (`256`–`512` on `block_size=13` in `bf16`) pay a Python callback round-trip every step—raising `--batch-size` (`1024`–`4096`) maximizes GPU utilization.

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
| Pre-Ampere GPU slow or errors with `bf16` | Use `--precision auto` or `--precision fp16` |
| Slow startup / XLA compile pause | Expected on step 1 (compiles fused graph). Use `--no-xla` only for quick debug runs |
| `Sampling produced no valid UTF-8 candidates` | Model is untrained or `--temperature` is too high; train longer, lower `--temperature`, or pass `--allow-invalid-utf8` |
| Resuming multi-GPU checkpoint on 1 GPU | Works cleanly: pass `--resume --strategy gpu` and lower `--batch-size` / raise `--grad-accum-steps` if VRAM is tighter |
| `MultiWorkerMirroredStrategy` hangs | Verify `TF_CONFIG` host/port/index match on every worker and firewall allows the port |

---

## 5. 20 Optimized & Commented Command-Line Examples

Every flag below is verified against `transformer_train.py`, `transformer_sample.py`, and `data/clean.py`.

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
