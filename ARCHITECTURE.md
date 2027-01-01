# PassGAN 3.0 Architecture & Development Guide

This document describes the design, architecture, data/execution flows, runtime contracts, and development conventions for **PassGAN 3.0** (Keras 3 / TensorFlow `2.22.1+` & optional JAX backend, Python `3.11–3.14`), alongside its legacy TF v1 WGAN-GP compatibility layer.

Related docs (kept updated together on every code change, along with test generation and test execution reporting any errors):
- **[README.md](README.md)** — installation, CLI reference, quick start, and presets.
- **[TUNING.md](TUNING.md)** — throughput tuning, hardware notes, power limits, and 34 CLI recipes.
- **[CHANGELOG.md](CHANGELOG.md)** — versioned changes, features, performance improvements, and file summary.
- **[BUGFIXES.md](BUGFIXES.md)** — bugfixes only, root causes, and test execution error logs.

---

## 1. System Overview & Module Architecture

PassGAN 3.0 separates the **modern Keras 3 byte-level causal Transformer** from the **legacy TF v1 (`tf.compat.v1`) WGAN-GP codebase** so `transformer_*.py` never calls `disable_v2_behavior()` and existing legacy checkpoints keep working untouched.

```mermaid
flowchart LR
    subgraph Modern["PassGAN 3.0 (Keras 3 Native)"]
        TM["transformer_model.py\n(config, tokenizer, layers,\nDistributedAdamW, streaming APIs)"]
        TT["transformer_train.py\n(tf.data pipeline, strategies,\nsteps_per_execution, ckpts)"]
        TS["transformer_sample.py\n(KV-cache sampler, GPU scorer,\nasync writer, ext merge sort)"]
        TT --> TM
        TS --> TM
    end

    subgraph Shared["Shared Utilities"]
        CON["console.py\n(color/log-file/stream routing)"]
        CLN["data/clean.py\n(wordlist cleaning)"]
        SH["run_antipublic_100m_and_crackstation.sh\n(2-GPU 100M + CrackStation workflow)"]
    end

    subgraph Legacy["Legacy WGAN-GP (TF v1 compat)"]
        MOD["models.py"]
        TRN["train.py"]
        SMP["sample.py"]
        CMP["compute.py / distributed.py / cluster.py"]
        TFL["tflib/"]
        TRN --> MOD
        SMP --> MOD
        MOD --> TFL
        TRN --> CMP
        SMP --> CMP
    end

    TT --> CON
    TS --> CON
    CLN --> CON
    SH --> TS
    SH --> TT
    SMP -. "distillation (--pretrain-samples)" .-> TT
```

### Key Repository Files
| Module | Responsibility |
| --- | --- |
| `transformer_model.py` | Pure-NumPy/stdlib `TransformerConfig`, `ByteTokenizer`, `MODEL_PRESETS`, `align_vocab_size`, streaming `iter_sampled_passwords`/`iter_scored_passwords`, chunked `enumerate_top_k`, vectorized fallback sampler, ASCII byte fast path; lazy Keras/TF imports for `LearnedPositionEmbedding`, `DecoderBlock`, `WarmupCosineSchedule`, `build_decoder_transformer`, `DistributedAdamW`, `configure_keras_backend`, `configure_runtime`, `build_strategy`, `compile_transformer`, `load_transformer_model`. |
| `transformer_train.py` | CLI training entry point, `tf.data` C++ byte ingestion, `AutoShardPolicy.DATA`, `--steps-per-execution` divisor adjustment, `--vocab-align`, `--low-memory`, atomic hard-link checkpoints, checkpoint pruning, `run_params.txt` + `training_state.json` resume state, OOM emergency checkpointing. |
| `transformer_sample.py` | CLI inference entry point supporting sampling (weight-sharing KV cache by default, non-KV sliced-head fallback), exact `log P` scoring (on-GPU reduction, external merge sort or `--no-sort`), chunked beam `--enumerate`, `--stdout`/`--stderr`, `BrokenPipeError` exit-`0`, bounded 1-slot async writer, raw binary writes, `--device {auto,cpu,gpu}`, `--low-memory`. |
| `console.py` | Timestamped ANSI/plain-text logger, `--log-file` live flushing, `ProgressReporter`, explicit `stream` routing (keeps candidate `stdout`/`stderr` clean). |
| `tflib/__init__.py` | Legacy variable registry; wraps `tf.Variable` in `with tf.name_scope(None):` so legacy checkpoint root names (`Generator.Input.W:0`) stay intact. |
| `models.py`, `train.py`, `sample.py`, `compute.py`, `distributed.py`, `cluster.py` | Legacy WGAN-GP implementation retained for backward compatibility and synthetic distillation export (`sample.py` also includes `--low-memory`). |
| `data/clean.py` | Optional ASCII/length wordlist pre-filter. |
| `run_antipublic_100m_and_crackstation.sh` | End-to-end 2-GPU parallel 50M+50M sampling + CrackStation human-only download/verify/decompress/`LC_ALL=C shuf`/training workflow with master tee log and `nvidia-smi` CSV telemetry. |

---

## 2. Model Architecture

### 2.1 Lossless Byte Tokenization & Tensor Core Alignment
- Raw UTF-8 bytes occupy IDs `0..255` (`BYTE_VOCAB_SIZE = 256`), eliminating `<unk>` tokens.
- Special tokens: `PAD = 256`, `BOS = 257`, `EOS = 258` (`DEFAULT_VOCAB_SIZE = 259`).
- Input window: `block_size = max_password_bytes + 1` (shifted causal pairs: `x = [BOS, b_0, ..., b_{k-1}, PAD...]`, `y = [b_0, ..., b_{k-1}, EOS, PAD...]`, `sample_weight = 1.0` on valid tokens and `0.0` on `PAD`).
- **Vocabulary alignment (`--vocab-align`):** New `transformer_train.py` runs default to `--vocab-align 8`, rounding `vocab_size` up (`259 → 264`; options `1`, `8`, `16`, `64`) via `align_vocab_size()` for Tensor Core GEMM tiling.
  - Existing `vocab_size=259` checkpoints (e.g., `antipublic12c_tf_small`) load and run unchanged.
  - At inference (KV cache, non-KV sampler, GPU batch scorer, and NumPy fallbacks), every unused token ID outside `0..255` and `eos_id` (`>= 259` or `PAD`/`BOS`) is masked to `-inf` so padded rows can never be emitted or distort `log P` normalization.

### 2.2 Decoder-Only Transformer Graph (`passgan_decoder_transformer`)
Built exclusively with `keras.layers` and `keras.ops` (no direct `tf.*` ops inside custom layers, keeping the architecture backend-portable between TensorFlow and JAX):

```text
tokens [B, block_size] (int32)
  -> Embedding(vocab_size, d_model, name="token_embedding")
  -> LearnedPositionEmbedding(max_len=block_size, d_model, name="position_embedding")
  -> Optional Dropout(dropout, name="embed_drop")          # omitted when dropout == 0.0
  -> n_layers x DecoderBlock(name="block_0" ... "block_{L-1}"):
       ln1 = LayerNormalization(eps=1e-5)
       attn = MultiHeadAttention(num_heads=n_heads, key_dim=d_model//n_heads,
                                 use_causal_mask=True, flash_attention=None)
       x = x + match_dtype(attn_drop(attn(ln1(x))), x)
       ln2 = LayerNormalization(eps=1e-5)
       ffn = Dense(d_model)(Dense(ff_dim, activation)(ln2(x)))
       x = x + match_dtype(ffn_drop(ffn), x)
  -> LayerNormalization(eps=1e-5, name="ln_f")
  -> Dense(vocab_size, use_bias=False, dtype="float32", name="lm_head")
  -> logits [B, block_size, vocab_size] (float32)
```

**Cross-policy dtype safety:** `_sublayer_dtype_kwargs(layer)` propagates each custom layer's deserialized `dtype_policy` into its child layers (`pos_emb`, `ln1`, `attn`, `ffn_in`, `ffn_out`, `ln2`, dropouts), and `_match_dtype(tensor, ref)` casts residual branches before addition. This prevents `AddV2` `bfloat16`/`float32` mismatches when reloading a `mixed_bfloat16` checkpoint under `float32` or `mixed_float16`.

### 2.3 Model Presets (`MODEL_PRESETS`)
| Preset | Layers | `d_model` | Heads | `ff_dim` | Default `max_password_bytes` | Exact Params (`v=259` / `v=264`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny` | 2 | 128 | 4 | 512 | 32 | `467,328` / `468,608` |
| `micro` | 4 | 256 | 4 | 1,024 | 16 | `3,296,512` / `3,299,072` |
| `mini` | 6 | 384 | 6 | 1,536 | 16 | `10,852,992` / `10,856,832` |
| `small` | 8 | 512 | 8 | 2,048 | 64 | `25,518,592` / `25,523,712` |
| `medium` | 12 | 768 | 12 | 3,072 | 64 | `85,503,744` / `85,511,424` |
| `large` | 16 | 1,024 | 16 | 4,096 | 64 | `202,138,624` / `202,148,864` |

*(Parameters = `V*d + T*d + L*(4*d + 4*(d^2+d) + (d*ff+ff) + (ff*d+d)) + 2*d + d*V`.)*

---

## 3. Training Architecture (`transformer_train.py`)

```mermaid
flowchart LR
    F["Wordlist file(s)\n(pre-shuffled on disk)"]
    TL["TextLineDataset\nnum_parallel_reads=min(files, threads)"]
    FL["Raw length filter\n(CRLF-safe substr clamp)"]
    SH["Bounded shuffle\n(--shuffle-buffer)"]
    RP["repeat().batch(global_batch,\ndrop_remainder=True)"]
    ENC["_encode_byte_batch_tf\n(single vectorized regex_replace,\ndecode_raw uint8 -> x, y, weights)"]
    OPT["Options: AutoShardPolicy.DATA\n+ private_threadpool_size"]
    PF["prefetch(--prefetch-buffer)"]
    FIT["Keras model.fit\n(strategy.scope + steps_per_execution)"]
    CK["Atomic save .tmp.keras -> os.replace\n+ hard-link latest.keras + prune"]

    F --> TL --> FL --> SH --> RP --> ENC --> OPT --> PF --> FIT --> CK
```

### Key Design Decisions
- **Single-stage vectorized CRLF handling:** Eliminated the redundant per-line `regex_replace` map stage; `_keep_line` checks effective length using `last_pos = tf.maximum(n - 1, 0)` (avoiding `INVALID_ARGUMENT` on empty lines in TF `Substr`), and `_encode_byte_batch_tf` strips trailing `\r` once per batch.
- **Multi-replica `MirroredStrategy` / `MultiWorkerMirroredStrategy` fixes:**
  - `DistributedAdamW` (`@register(package="passgan")`) is selected automatically by `compile_transformer()` when `grad_accum_steps > 1` and `_needs_distributed_grad_accum(tf)` is true (`num_replicas > 1` or `"Mirrored"` strategy). It works around Keras `3.16.0`'s `merge_call`-inside-replica-context-`tf.cond` crash by running the accumulation/update `tf.cond` in cross-replica context via `merge_call`.
  - Accumulates gradients locally per replica (handling `tf.IndexedSlices` via `scatter_add`), reduces **once per optimizer step** via `batch_reduce_to(ReduceOp.SUM)` (cutting PCIe/LAN traffic by `grad_accum_steps×`), applies per-variable `clipnorm` (or `clipvalue`), excludes `bias`/`gamma`/`beta`/`embedding` from weight decay, zeroes all accumulators after `tf.control_dependencies` on the reduced tensors, supports `use_ema`, and explicitly rejects `global_clipnorm` with `NotImplementedError`.
  - `OneDeviceStrategy` and the default strategy stay on plain `keras.optimizers.AdamW`.
  - `AutoShardPolicy.DATA` is set on `tf.data.Options` (guarded for mocks) so single-file wordlists work cleanly across replicas.
  - `jit_compile` is automatically disabled when `num_replicas > 1` (with an info log) because Keras 3 does not support multi-replica `jit_compile=True`.
- **Execution batching (`--steps-per-execution`):** Defaults to `16` on GPU (`1` on CPU / `--low-memory`). Because Keras 3 executes whole multiples of `steps_per_execution` (otherwise overshooting `--steps`), `transformer_train.py` selects the largest divisor of `remaining_steps` `<= min(requested, save_every, remaining_steps)`. Checkpointing triggers on `current_step - last_saved >= save_every` so mid-run saves are never skipped.
- **Atomic checkpointing & resume state:**
  - `_atomic_save_model_and_latest()` serializes `.tmp.keras` once, atomically swaps into `model_<step>.keras`, and hard-links `latest.keras` (falling back to `shutil.copy2` across filesystems).
  - `_prune_old_checkpoints()` enforces `--keep-checkpoints` while protecting the just-saved checkpoint and never removing `latest.keras`.
  - Output directory persists `transformer_config.json`, `run_params.txt` (reloaded on `--resume`, overridden by any explicit CLI flag), and `training_state.json`.
  - `KeyboardInterrupt` and OOM exceptions attempt an emergency checkpoint save; OOM logs concrete tuning hints.

---

## 4. Inference Architecture (`transformer_sample.py`)

```mermaid
flowchart TD
    M["Loaded .keras model\n(compile=False)"]
    SW{"Mode"}
    KV["_make_keras_kv_batch_sampler\n(default on TF unless --no-kv-cache)\nfused QKV + KV cache in tf.while_loop"]
    NKV["_make_keras_batch_sampler\n(fallback / --no-kv-cache)\n_build_pos_logits_runner (sliced ln_f+lm_head)"]
    Q["Bounded 1-slot queue\n(overlaps GPU batch N+1 with CPU batch N)"]
    ENC["_encode_generated_batch_bytes\n(pure-ASCII bypasses UTF-8 decode/encode)"]
    WR["_open_raw_output_writer\n(binary file / .buffer, BrokenPipeError -> 0)"]
    SC["_make_keras_batch_scorer\n(on-GPU log_softmax, safe_filler NaN guard)\n-> external merge sort or --no-sort"]
    EN["enumerate_top_k\n(chunked beam search, bounded seen_completed)"]

    M --> SW
    SW -- "sample" --> KV
    KV -. "layout fallback" .-> NKV
    KV --> Q --> ENC --> WR
    NKV --> Q
    SW -- "--score-file" --> SC
    SW -- "--enumerate" --> EN
```

### Key Design Decisions
- **Weight-sharing KV-cache sampler (`_make_keras_kv_batch_sampler`):**
  - Extracts existing `token_embedding`, `position_embedding`, `block_0..L-1`, `ln_f`, and `lm_head` weights directly (no retraining or checkpoint format change).
  - Fuses `Q/K/V` into one `[d_model, 3 * d_model]` matmul per layer, uses `tf.reshape` (zero transpose at seq len `1`), preserves `compute_dtype` from `block_0.dtype_policy` (works on cross-policy reloaded `bf16` models), keeps `LayerNormalization`, attention score masking/softmax, and `lm_head` in `float32`, prefills the prefix, and skips trailing KV steps via `tf.cond` once `pos + 1 >= block_size` or all rows finish.
  - Cuts decode FLOPs by `~12.9×` (`max_password_bytes=12`), `~32.8×` (`32`), and `~64.7×` (`64`). Falls back cleanly to `_make_keras_batch_sampler` if layer layout differs or backend is not TensorFlow.
  - Sampling (`_sample_tokens_tf`) runs entirely on-device with compile-time Python `int` `k` for XLA `top_k`, `tf.random.stateless_categorical`, and full padded-vocab masking.
- **Sliced final head (`_build_pos_logits_runner`):** Used by `_make_keras_logits_fn` and the non-KV batch sampler; builds a weight-sharing backbone up to `ln_f.input` and slices rank-3 `[B, 1, d_model]` before `ln_f` → `lm_head`.
- **Exact on-GPU batch scorer (`_make_keras_batch_scorer`):** Returns `[B]` `float32` sequence log-probabilities instead of `[B, block_size, vocab]`. Uses a valid non-masked `safe_filler` token ID (`< 256`, not `PAD`/`BOS`) at padded positions so masked `-inf * 0.0` never produces `NaN`.
- **Async streaming writer (`_run_async_batch_sampling`):** Single-slot `queue.Queue(maxsize=1)` overlaps generation of batch `N+1` with decode/write of batch `N` (`O(2 * batch_size)` RAM), preserving exact `num_samples`, OOM batch halving, empty-batch guards, and `BrokenPipeError` propagation.
- **External merge sort (`_write_sorted_scored_stream`):** Keeps `--score-file` RAM bounded by `--sort-chunk-size` and caps open run files to `_MAX_OPEN_MERGE_RUNS = 64` (single-chunk fast path touches no temp files; `--no-sort` streams directly in input order).
- **Fixed `input_signature`:** All compiled TF inference functions (`_forward`, `_forward_step`, `_score_batch`, `_sample_loop`, `_kv_sample_loop`) pin input signatures to prevent `tf.function` retracing across partial/OOM-backed-off batches.
- **Clean stdio & pipe handling:** `--stdout` / `--stderr` (or `-o -`/`stdout`/`stderr`) automatically route status logs to the opposite stream via `console.configure_from_args(..., stream=...)`, and `BrokenPipeError` redirects the closed fd to `os.devnull` and exits `0`.

---

## 5. Runtime, Backend & Precision Policy

- **Backend selection (`configure_keras_backend`):** `--backend {auto,tensorflow,jax}` sets `KERAS_BACKEND` **before** importing `keras`. If `jax` is requested and missing, raises a `RuntimeError` with the install command (`pip install -U "jax[cuda12]"` / `"jax[cuda13]"`).
  - TensorFlow backend uses `tf.distribute` (`MirroredStrategy`, `MultiWorkerMirroredStrategy`, `OneDeviceStrategy`) and TF/XLA KV-cache inference.
  - JAX backend uses `keras.distribution.DataParallel` on multi-GPU hosts and pure-Keras inference fallbacks (no `tf.*` calls inside core model layers).
- **Auto precision (`configure_runtime`):**
  - TensorFlow GPU `SM >= 8.0` (Ampere/Ada/Hopper) → `mixed_bfloat16`
  - TensorFlow GPU `SM 7.x` (Volta/Turing) → `mixed_float16`
  - TensorFlow GPU `SM < 7.0` (Pascal/Maxwell, where FP16 lacks Tensor Cores and throttles heavily) or failed device query or CPU → `float32`
  - JAX GPU → `mixed_bfloat16` (CPU → `float32`)
- **Flash Attention reporting:** Checks `keras.config.is_flash_attention_enabled()` after `enable_flash_attention()`. On Keras `3.16`'s TensorFlow backend, Flash Attention is unsupported (`is_flash_attention_enabled()` remains `None`), so PassGAN logs `flash_attention=False` honestly with an info note instead of claiming Flash Attention is active.
- **Low-memory guardrails:** Both `transformer_train.py` and `transformer_sample.py` warn when `--low-memory` is enabled while GPUs are visible (since `--low-memory` disables XLA and caps batch size).

---

## 6. Development Details & Conventions

### Checkpoint & Serialization Contract
- Every custom serializable object (`LearnedPositionEmbedding`, `DecoderBlock`, `WarmupCosineSchedule`, `DistributedAdamW`) is registered under `package="passgan"` and listed in `load_transformer_model()`'s `custom_objects` (which loads with `compile=False` so optimizer changes never break inference or fine-tuning of saved `.keras` checkpoints).
- When modifying layers or presets:
  - Keep core layer `call()` methods strictly in `keras.ops` (no direct `tf.*` imports inside `_build_serializable_classes()`).
  - Preserve `_sublayer_dtype_kwargs()` and `_match_dtype()` so mixed-precision checkpoints remain reloadable under any global policy.
  - Keep `estimate_param_count(config)` exact against `model.count_params()`.
  - Preserve `vocab_size` backward compatibility: `transformer_sample.py` reads `model.output_shape` / `lm_head` shape and masks unused rows automatically.
- Do not call `tf.compat.v1.disable_v2_behavior()` from any `transformer_*.py` module.

### Testing Strategy
- **111 unit & integration tests** across 10 modules under `tests/` (`22` in `tests/test_transformer.py`).
- Legacy TF v1 tests call `disable_v2_behavior()`, so TF2/Keras 3 integration tests in `tests/test_transformer.py` run in **isolated subprocesses** (`subprocess.run([sys.executable, "-c", ...])`) to avoid global eager/graph state contamination during `unittest discover`.
- Mocked tests (`_FakeKerasBackend`, `fake_tf`) validate CLI flags, runtime policies (`SM 6.1`/`7.5`/`8.6`), honest Flash Attention reporting, `configure_keras_backend`, `stdio`/external sort, checkpoint retention, and single-stage `tf.data` construction without requiring GPUs or JAX.
- Live TF2/Keras 3 subprocess tests verify `build → fit → save → load`, cross-policy `bfloat16` reload, `tf.while_loop` and KV-cache parity (`float32`, `mixed_bfloat16`, `mixed_float16`, `prefix=""`/`"ab"`, `jit=False`/`True`, `vocab_size=264`), `micro`/`mini` presets, CRLF empty/boundary `tf.data` lines, `--steps-per-execution` exact stopping/checkpointing, GPU batch scorer, async writer, ASCII fast path, and 2-replica `MirroredStrategy` matrix/parity/resume.
- Known environment notes: CUDA is unavailable in the local test environment (`cuInit: UNKNOWN ERROR (303)`), so multi-replica tests run on 2 logical CPU devices, and `jax` is not installed in `passgan3` (JAX paths are mock-verified).

### Documentation & Test Maintenance Contract
Every code change or modification must update the full documentation + test group together (and keep `/home/user/projects/PassGAN` synced):
- `README.md`
- `TUNING.md`
- `ARCHITECTURE.md` (repo + conversation artifact)
- `CHANGELOG.md`
- `BUGFIXES.md`
- **Tests:** generate/update relevant tests and execute them, reporting any errors (and recording fixes/errors in `BUGFIXES.md`).
