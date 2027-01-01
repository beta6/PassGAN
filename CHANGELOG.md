# PassGAN Changelog

All notable **features, performance optimizations, presets, CLI additions, docs, scripts, and releases** are recorded here (following [Keep a Changelog](https://keepachangelog.com/)). For detailed bug Symptom / Root Cause / Fix write-ups and test-execution error logs, see **[BUGFIXES.md](BUGFIXES.md)**.

Related docs (maintained together on every code change, along with test generation and test execution reporting any errors):
- **[BUGFIXES.md](BUGFIXES.md)** — bugfixes only, root causes, and test execution error logs.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — system architecture, pipeline diagrams, and development contract.
- **[README.md](README.md)** — installation, CLI reference, quick start, and presets.
- **[TUNING.md](TUNING.md)** — performance tuning, hardware guidance, power caps, and 34 CLI recipes.

> **Scope note:** Earlier post-`v3.0.0` low-memory/speed changes kept `models.py` and the Transformer architecture untouched. In the weak-GPU speed overhaul, the user explicitly authorized adding the `micro`/`mini` presets, Tensor Core-aligned `--vocab-align`, and multi-backend (`tensorflow`/`jax`) support — leaving legacy `models.py`, existing `tiny`/`small`/`medium`/`large` presets, and pretrained `.keras` checkpoints backward-compatible.

---

## [Unreleased] — Post-`v3.0.0` (Working Tree on `49de6ab`)

### Added
- **Model presets (`transformer_model.py`):** Added `micro` (`4L/256d/4H/1024ff`, `3,296,512` params at `v=259` / `3,299,072` at `v=264`) and `mini` (`6L/384d/6H/1536ff`, `10,852,992` / `10,856,832`) for 2–6 GB / modest GPUs.
- **Tensor Core-aligned vocabulary (`--vocab-align`):** Added `align_vocab_size()` (`1`, `8`, `16`, `64`; default `8` in `transformer_train.py`: `259 → 264`). All sampling, scoring, and enumeration paths mask padded rows (`>= 256` except `EOS`, or `>= tokenizer.vocab_size` in NumPy) to `-inf`.
- **Keras 3 multi-backend (`--backend {auto,tensorflow,jax}`):** Added `configure_keras_backend()` and `_active_keras_backend()` across `transformer_model.py`, `transformer_train.py`, and `transformer_sample.py`, keeping custom layers pure `keras.ops`, supporting JAX `keras.distribution.DataParallel`, and providing pure-Keras inference fallbacks.
- **Weight-sharing KV-cache sampler (`transformer_sample.py`):** `_make_keras_kv_batch_sampler()` + shared `_sample_tokens_tf()` enabled by default on TensorFlow (`--no-kv-cache` to disable for benchmarking). Works on existing `.keras` checkpoints with zero retraining or format change.
- **Execution batching (`--steps-per-execution`):** Added to `transformer_train.py` and `compile_transformer()` (defaults to `16` on single-GPU, `1` on CPU/`--low-memory`/multi-replica TF `MirroredStrategy`; auto-adjusted to divide `remaining_steps` and capped at `--save-every`, and defensively clamped to `1` under multi-replica TF strategies to avoid Keras `3.16.0`/TF `2.22.1`'s `multi_step_on_iterator` crash).
- **Low-memory, streaming & stdio flags:**
  - `console.py`: optional `stream` parameter on `configure_from_args()`.
  - `transformer_model.py`: `iter_sampled_passwords()`, `iter_scored_passwords()`, chunked `enumerate_top_k()` with bounded `seen_completed`, `_is_oom_error()`, `_select_step_logits()`.
  - `transformer_sample.py`: `--stdout`, `--stderr`, `-o -`/`stdout`/`stderr` (with automatic opposite-stream log routing), `--flush-every`, `--no-sort`, `--sort-chunk-size`, disk-backed external merge sort (`_write_sorted_scored_stream`, `_MAX_OPEN_MERGE_RUNS = 64`), `--low-memory` (`batch=64`, `beam=64`, `sort_chunk=25000`, caps threads, disables XLA, warns on GPUs), `--device {auto,cpu,gpu}`, `--cpu-threads`, `--inter-op-threads`, `_log_memory_headroom()`.
  - `transformer_train.py`: `--low-memory` (`batch=32`, `grad_accum=8`, `shuffle=8192`, `prefetch=1`, `keep_checkpoints=2`, caps threads, disables XLA, warns on GPUs), `--prefetch-buffer`, `--keep-checkpoints` + `_prune_old_checkpoints()` (persisted in `run_params.txt`), GPU hiding for `--strategy cpu`, `_log_training_resource_headroom()`, emergency OOM checkpoint save.
  - `sample.py`: `--low-memory` (`batch_size=16`, `flush_every=10`, `cpu_threads=min(4, cores)`, `inter_op_threads=2`).
- **Distributed optimizer (`transformer_model.py`):** Registered `DistributedAdamW` (for `MirroredStrategy` / multi-replica `grad_accum_steps > 1`), plus `AutoShardPolicy.DATA` and multi-replica `jit_compile=False` handling in `transformer_train.py`.
- **Workflow scripts:**
  - Added `run_antipublic_100m_and_crackstation.sh` (`294` lines) — parallel 2-GPU 50M+50M AntiPublic 100M sampling (1-GPU/CPU fallback), CrackStation human-only download (with torrent fallback), `gzip -t`, decompress, `LC_ALL=C shuf`, auto 2-GPU/1-GPU/CPU training, `CPU_THREADS=30`, `GPU_POWER_PCT=85` advisory (`APPLY_GPU_POWER_LIMIT=0`), master tee log with `EXIT` trap, and `nvidia-smi` CSV telemetry (`LOG_GPU_STATS=1`).
  - Added `train_crackstation_2x3060_mirrored_80pct.sh` — dedicated 2× RTX 3060 12 GB `MirroredStrategy` script for already-shuffled `data/crackstation.txt` (`mini`, `max_password_bytes=12`, `vocab_align=8` → `264`, `batch_size=2048`/GPU, `grad_accum=1`, `lr=4e-4`, `steps=100000`, `save_every=5000`, `keep_checkpoints=3`, `steps_per_execution=1`, auto-resume if `checkpoints/latest.keras` exists, direct conda `passgan3` binary, `CPU_THREADS=30`, `INTER_OP_THREADS=3`, guarded `80%` / `136 W` power limit at start, master tee log + `nvidia-smi` CSV telemetry).
- **Documentation:**
  - Added `ARCHITECTURE.md` (with Mermaid pipeline diagrams, preset/runtime/testing contracts; also mirrored as a conversation artifact).
  - Separated `CHANGELOG.md` from `BUGFIXES.md` as part of the standing 5-doc + test-execution update group (`README.md`, `TUNING.md`, `ARCHITECTURE.md`, `BUGFIXES.md`, `CHANGELOG.md`).
  - Expanded `README.md` and `TUNING.md` to **34** commented CLI examples (low-resource sampling & powerful training, `2× RTX 3060 12 GB` + `38 CPU / 40 GB RAM` training/sampling/benchmarks, full-speed generation, GPU-vs-CPU guidance, 80%–90% power/thermal limits).
- **Tests (`tests/test_transformer.py`):** Expanded from `14` → `23` tests (`112` total across 10 modules under `tests/`):
  - `test_streaming_step_logits_and_oom_backoff`
  - `test_sample_stdio_output_low_memory_and_external_sort`
  - `test_low_memory_training_sampling_and_checkpoint_retention`
  - `test_cross_policy_bfloat16_reload_under_float32_and_fp16`
  - `test_fast_tf_batch_sampler_parity_and_top_k_top_p`
  - `test_gpu_batch_scorer_async_writer_and_ascii_fast_path`
  - `test_mirrored_strategy_training_grad_accum_and_resume`
  - `test_kv_cache_parity_aligned_vocab_and_steps_per_exec`
  - `test_crackstation_2x3060_script_syntax_and_cli_flags`

### Performance
- **KV-cache autoregressive decoding (fused QKV, weight-sharing):** Cuts decode FLOPs by `~12.9×` (`max_password_bytes=12`), `~32.8×` (`32`), and `~64.7×` (`64`). Measured CPU speedup in `passgan3`:
  - `tiny max_b=12 B=128`: `352 → 2,075 pw/s` (**`5.89×`**, `jit=False`) / `577 → 2,238 pw/s` (**`3.88×`**, `jit=True`)
  - `tiny max_b=32 B=64`: `63 → 553 pw/s` (**`8.72×`**, `jit=False`) / `135 → 693 pw/s` (**`5.13×`**, `jit=True`)
  - `micro max_b=12 B=64`: `71 → 597 pw/s` (**`8.45×`**, `jit=False`) / `156 → 815 pw/s` (**`5.23×`**, `jit=True`)
- **Non-KV on-GPU `tf.while_loop` sampler & sliced `ln_f` + `lm_head` runner** (`_make_keras_batch_sampler`, `_build_pos_logits_runner`).
- **Exact on-GPU batch scoring** (`_make_keras_batch_scorer`, returning `[B]` floats instead of `[B, block_size, vocab]`).
- **Bounded 1-slot async sampling writer** (`_run_async_batch_sampling`), overlapping generation of batch `N+1` with decode/write of batch `N`.
- **Raw binary output & pure-ASCII byte fast path** (`_encode_generated_batch_bytes`, `_decode_generated_batch`, `_open_raw_output_writer`, `_write_raw_lines`).
- **Vectorized NumPy fallback sampler** (`_sample_next_tokens_batch`).
- **Fixed `input_signature`** on `_forward`, `_forward_step`, `_score_batch`, `_sample_loop`, and `_kv_sample_loop` to prevent retracing.
- **Single-stage vectorized CRLF stripping** in `tf.data` (`_make_tf_dataset`, `_encode_byte_batch_tf`).
- **Once-per-step distributed gradient reduction** (`batch_reduce_to(ReduceOp.SUM)`) in `DistributedAdamW`.
- **Single-serialization atomic checkpointing** (`_atomic_save_model_and_latest`: `.tmp.keras` → `os.replace` → hard-link `latest.keras`).

### Changed
- `configure_runtime(precision="auto")` now selects `mixed_float16` only on `SM 7.x` (Volta/Turing) and stays `float32` on `SM < 7.0` (Pascal/Maxwell) or unknown compute capability; logs honest `is_flash_attention_enabled()` status.
- `transformer_train.py` defaults new runs to `--vocab-align 8` (`264`), `--steps-per-execution 16` on GPU (`1` on CPU/`--low-memory`), and `AutoShardPolicy.DATA`.
- Hardened CrackStation shell scripts: `train_crackstation_2x3060_mirrored_80pct.sh` adds `STRICT_POWER_LIMIT=0` (default warns and continues if `sudo` fails; `=1` aborts), checks current `power.limit` before invoking `sudo -n` / interactive `/dev/tty` `sudo`, prefers the direct conda env `python` binary (preserving `Ctrl+C` emergency checkpoint saves), and passes `--preset`/`--max-password-bytes`/`--vocab-align` if `transformer_config.json` is absent on `--resume`. Both scripts guard `nvidia-smi` exit codes and `min_w > 0`/`max_w > 0` bounds.

### Fixed
See **[BUGFIXES.md](BUGFIXES.md)** for full root-cause analyses of:
1. `MirroredStrategy` `merge_call`-in-`tf.cond` crash with `gradient_accumulation_steps > 1`.
2. Cross-policy `bfloat16` checkpoint reload `AddV2` dtype mismatch.
3. Legacy `tflib.param` variable scope prefix regression.
4. Scorer `NaN` guard (`safe_filler`) at padded positions.
5. `BrokenPipeError` clean exit `0` on piped `--stdout`/`--stderr`.
6. Missing pretrained binary stub fallback & flaky strict-UTF-8/stderr test fixes.
7. Pre-Volta `precision="auto"` FP16 trap and misleading `flash_attention=True` log on TF backend.
8. Empty-line `tf.strings.substr` `INVALID_ARGUMENT` and Keras 3 `steps_per_execution` overshoot.
9. `README.md` `--clipnorm` wording, duplicate `### 5.` heading, and stale test count.
10. CrackStation shell scripts: `nvidia-smi` `[N/A]` `0 W` clamp, error-line GPU count, `sudo` TTY handling, direct conda `python` resolution, and missing-config `--resume` guard.
11. `MirroredStrategy` `steps_per_execution > 1` crash in Keras `3.16.0`/TF `2.22.1` `multi_step_on_iterator` (clamped to `1` in `transformer_train.py`, `compile_transformer()`, and `train_crackstation_2x3060_mirrored_80pct.sh`).

### Modified & Added Files (Since `v3.0.0`)

| File | Summary |
| --- | --- |
| `transformer_model.py` | Cross-policy dtype fixes, vectorized sampling, streaming `iter_*` APIs, ASCII fast path, chunked enumeration, OOM backoff, `DistributedAdamW`, `micro`/`mini` presets, `align_vocab_size`, `configure_keras_backend`/`jax`, `SM < 7` `float32`, honest Flash Attention check, `steps_per_execution`, padded-vocab masking. |
| `transformer_sample.py` | `stdout`/`stderr`, external merge sort, `--low-memory`, `--device`, `--backend`, `--no-kv-cache`, weight-sharing KV-cache sampler, `_build_pos_logits_runner`, on-GPU sampler & scorer, padded-vocab masking, async writer, raw binary writer, `BrokenPipeError` exit. |
| `transformer_train.py` | `--low-memory`, `--prefetch-buffer`, `--keep-checkpoints`, `--steps-per-execution` (divisor-adjusted), `--vocab-align`, `--backend`, single-stage CRLF stripping, atomic hard-link checkpoints, headroom/OOM handling, `AutoShardPolicy.DATA`, multi-replica `jit_compile=False`. |
| `sample.py` | `--low-memory` defaults. |
| `console.py` | Optional `stream` argument in `configure_from_args`. |
| `tflib/__init__.py` | `tf.name_scope(None)` preserving legacy root variable names. |
| `tests/test_transformer.py` | Expanded `14` → `23` tests covering all post-`v3.0.0` features, scripts, and bugfixes. |
| `tests/test_autotune_and_params.py` | Stub checkpoint fallback when `pretrained/` binaries are absent. |
| `run_antipublic_100m_and_crackstation.sh` | Automated 2-GPU 100M sampling + CrackStation workflow script (`294` lines). |
| `train_crackstation_2x3060_mirrored_80pct.sh` | Dedicated 2× RTX 3060 `MirroredStrategy` script for already-shuffled `data/crackstation.txt` at 80% (`136 W`) GPU power with auto-resume. |
| `ARCHITECTURE.md` | New architecture, Mermaid diagrams, and development guide (+ conversation artifact). |
| `BUGFIXES.md` | Separated bugfixes-only log with root causes and test error history. |
| `CHANGELOG.md` | New versioned changelog separated from `BUGFIXES.md`. |
| `README.md` | Updated presets, flags, links, `111`-test count, and 34 examples. |
| `TUNING.md` | Updated presets, KV-cache benchmarks, `SM < 7`/Flash Attention/JAX notes, `--steps-per-execution`, troubleshooting, and examples #21–#34. |

---

## [3.0.0] — `49de6ab` (over `v2.0.0` / `3c034cd`)

### Added
- Standalone native TF2/Keras 3 byte-level decoder-only Transformer (`transformer_model.py`, `transformer_train.py`, `transformer_sample.py`, `tests/test_transformer.py`), leaving legacy `models.py` intact.
- Presets: `tiny` (`467,328`), `small` (`25,518,592`), `medium` (`85,503,744`), `large` (`202,138,624`).

### Changed
- Updated `requirements.txt` for Python `3.11–3.14`: `tensorflow[and-cuda]>=2.22.1,<3.0.0`, `keras>=3.12.0,<4.0.0`, pinned `numpy>=2.1.0,<2.6.0` (avoids `tensorflow#131900`), noted `tensorboard` is no longer bundled in TF `2.22+`.
- Updated `DISTRIBUTED_MODELS.md`, `README.md`, `TUNING.md`, and `.gitignore`.

---

## [2.0.0] — `3c034cd`
- Legacy WGAN-GP release with `DISTRIBUTED_MODELS.md` architecture evaluation, multi-CPU/GPU compute helpers, LAN coordinator, wordlist cleaner (`data/clean.py`), and checkpoint resume tooling.
