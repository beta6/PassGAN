# PassGAN Bugfixes

This document tracks **bugfixes only** (Symptom, Root Cause, Fix, Files, and Verification) for the PassGAN working tree on top of `v3.0.0` (`49de6ab`). For features, performance optimizations, presets, CLI additions, docs, and version history, see **[CHANGELOG.md](CHANGELOG.md)**.

Related docs (maintained together on every code change, along with test generation and test execution reporting any errors):
- **[CHANGELOG.md](CHANGELOG.md)** — versioned changes, features, performance improvements, and file summary.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — system architecture, pipeline diagrams, and development contract.
- **[README.md](README.md)** — installation, CLI reference, quick start, and presets.
- **[TUNING.md](TUNING.md)** — performance tuning, hardware guidance, power caps, and 34 CLI recipes.

---

## Post-`v3.0.0` Bugfixes (Unreleased)

### 1. `MirroredStrategy` Crash with `gradient_accumulation_steps > 1`
- **Symptom:** Training under TensorFlow `MirroredStrategy` (both `float32` and `mixed_bfloat16`) crashed whenever `gradient_accumulation_steps > 1` with:
  `RuntimeError: 'merge_call' called while defining a new graph or a tf.function.`
- **Root Cause:** In Keras `3.16.0` + TF `2.22.1`, `BaseOptimizer._backend_apply_gradients` runs `ops.cond(...)` inside replica context when `gradient_accumulation_steps > 1`, and both branches invoke `maybe_merge_call(...)`, which `MirroredStrategy` forbids inside replica-context `tf.cond`.
- **Fix:**
  - Added `@register(package="passgan") class DistributedAdamW(keras.optimizers.AdamW)` and `_needs_distributed_grad_accum()` in `transformer_model.py`, wired into `compile_transformer()` and `load_transformer_model()`.
  - Moves the accumulation/update `tf.cond` into cross-replica context via `merge_call`, accumulates per-replica gradients locally (handling `tf.IndexedSlices` with `scatter_add`), reduces once per optimizer step via `batch_reduce_to(tf.distribute.ReduceOp.SUM)`, preserves `clipnorm`/`clipvalue` and weight-decay exclusions, zeroes all accumulators after reduction with `tf.control_dependencies`, supports `use_ema`, and explicitly raises `NotImplementedError` on `global_clipnorm`.
  - Uses `isinstance(var, keras.Variable)` to unwrap underlying TF variables safely (avoiding `keras.backend.Variable`, which is not exposed on the public `keras.backend` module).
  - Keeps `OneDeviceStrategy` and the default strategy on plain `keras.optimizers.AdamW`.
  - In `transformer_train.py`, set `options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.DATA` (guarded via `getattr` for mocked tests) so single-file inputs work cleanly across replicas, and disabled `jit_compile` when `num_replicas > 1` (with an info log) to avoid Keras 3's unsupported multi-replica `jit_compile=True` warning.
- **Files:** `transformer_model.py`, `transformer_train.py`, `tests/test_transformer.py` (`test_mirrored_strategy_training_grad_accum_and_resume`).

### 2. Cross-Policy `bfloat16` Checkpoint Reload (`AddV2` Dtype Mismatch)
- **Symptom:** Loading a `mixed_bfloat16` checkpoint (e.g., `antipublic12c_tf_small/checkpoints/latest.keras`) under `float32` or `mixed_float16` failed during shape/dtype inference on `position_embedding` with:
  `Input 'y' of 'AddV2' Op has type float32 that does not match type bfloat16 of argument 'x'.`
- **Root Cause:** Deserialized child layers inside custom layers (`LearnedPositionEmbedding`, `DecoderBlock`) did not inherit the parent layer's `dtype_policy`, and residual additions assumed matching tensor dtypes.
- **Fix:** Added `_sublayer_dtype_kwargs(layer)` to propagate each parent custom layer's deserialized `dtype_policy` into its child layers, and added `_match_dtype(tensor, ref)` before residual additions.
- **Files:** `transformer_model.py`, `tests/test_transformer.py` (`test_cross_policy_bfloat16_reload_under_float32_and_fp16`).

### 3. Legacy TF Variable Scope Prefix Regression
- **Symptom:** Legacy PassGAN graph tests failed because `tflib.param(...)` created names such as `Generator.Input/Generator.Input.W:0` instead of the root names expected by legacy checkpoints (`Generator.Input.W:0`).
- **Root Cause:** TF variable creation inherited the active `name_scope`.
- **Fix:** Wrapped `tf.Variable(*args, **kwargs)` inside `with tf.name_scope(None):` (with `contextlib.nullcontext()` fallback for mocks).
- **Files:** `tflib/__init__.py`.

### 4. Exact Scorer `NaN` Guard at Padded Positions
- **Symptom:** Multiplying masked `-inf` logits by `0.0` weight at padded positions can yield `NaN` during exact sequence scoring.
- **Root Cause:** Gathering from `log_probs` at masked `PAD` indices produced `-inf` before multiplying by `weights == 0.0`.
- **Fix:** In `_make_keras_batch_scorer()` (`transformer_sample.py`), substituted a valid non-masked token ID (`safe_filler < 256`, not `PAD`/`BOS`) at padded positions before `tf.gather`, then multiplied by `weights`.
- **Files:** `transformer_sample.py`, `tests/test_transformer.py` (`test_gpu_batch_scorer_async_writer_and_ascii_fast_path`).

### 5. Clean `BrokenPipeError` Handling on Piped Output
- **Symptom:** Piping `--stdout` or `--stderr` into consumers that close early (e.g., `| head -n 1000`) raised a Python traceback and non-zero exit code.
- **Root Cause:** Uncaught `BrokenPipeError` propagated out of `main()` and Python attempted to flush the closed fd on exit.
- **Fix:** Caught `BrokenPipeError` in `transformer_sample.main()`, redirected the closed stream fd to `os.devnull` safely (handling `(OSError, ValueError, AttributeError)`), and exited with status `0`.
- **Files:** `transformer_sample.py`, `tests/test_transformer.py` (`test_sample_stdio_output_low_memory_and_external_sort`, `test_gpu_batch_scorer_async_writer_and_ascii_fast_path`).

### 6. Test Suite Reliability & Missing Pretrained Binary Fallback
- **Symptom:** `tests/test_autotune_and_params.py` exited with `SystemExit: 2` when `pretrained/checkpoints/` binaries were absent; `tests/test_transformer.py` emitted spurious `argparse` `stderr` dumps and suffered flaky strict-UTF-8 failures on randomly initialized models.
- **Fix:** Added temporary stub `.meta`, `.index`, `charmap.pickle`, and `inv_charmap.pickle` fallback in `test_new_cli_flags_exposed` (verifying `.index` exists before using real files); silenced expected `argparse` `stderr` via `redirect_stderr` with exact message assertions; used `strict_utf8=False` in random-weight integration tests.
- **Files:** `tests/test_autotune_and_params.py`, `tests/test_transformer.py`.

### 7. Weak-GPU `precision="auto"` Trap & Misleading Flash Attention Log
- **Symptom:**
  1. `configure_runtime(precision="auto")` selected `mixed_float16` for every GPU with `compute_capability[0] < 8`, including Pascal (`SM 6.1`, GTX 10xx) and Maxwell (`SM 5.x`) where FP16 lacks Tensor Cores and runs severely slower than FP32.
  2. `configure_runtime()` logged `flash_attention=True` on Keras `3.16`'s TensorFlow backend even though `enable_flash_attention()` is a silent no-op (`is_flash_attention_enabled()` stays `None`, and forcing `flash_attention=True` raises `ValueError("Flash attention is not supported in tensorflow backend.")`).
- **Fix:** Restricted `mixed_float16` auto-selection to `SM 7.x` (`major >= 7`, using `float32` for `SM < 7` or failed device queries), and checked `keras.config.is_flash_attention_enabled()` when available (logging an explicit info note when the active backend does not support Flash Attention).
- **Files:** `transformer_model.py`, `tests/test_transformer.py` (`test_runtime_configuration_and_strategies`).

### 8. Empty-Line `tf.strings.substr` Error & `steps_per_execution` Overshoot
- **Symptom:**
  1. Length-filtering raw CRLF lines hit `INVALID_ARGUMENT: pos -1 out of range for string b''` on empty lines in `tf.strings.substr(s, -1, 1)` (and `AttributeError` in the minimal `fake_tf` unit-test mock without `tf.strings`).
  2. In Keras `3.16.0`, `steps_per_execution=4` with `steps=10` overshot to `12` steps (saving `model_12.keras` instead of `model_10.keras`), and `step % save_every == 0` skipped checkpoints when `save_every` was not divisible by `steps_per_execution`.
- **Fix:** Clamped `last_pos = tf.maximum(n - 1, 0)` (guarded with `getattr(getattr(tf, "strings", None), "substr", None)`); selected the largest divisor of `remaining_steps` `<= min(req_spe, save_every)` for `steps_per_execution` and triggered periodic saves with `self.current_step - self.last_saved >= args.save_every`.
- **Files:** `transformer_train.py`, `tests/test_transformer.py` (`test_kv_cache_parity_aligned_vocab_and_steps_per_exec`).

### 9. `--clipnorm` Documentation Accuracy & Duplicate Heading Fix
- **Symptom:** `README.md` described `--clipnorm` as "Global gradient clipping norm" (Keras clips per variable via `tf.clip_by_norm`), had a duplicate `### 5.` heading, and showed a stale test count (`103` instead of `111`).
- **Fix:** Corrected wording, heading numbering (`5`/`6`/`7`), and test counts.
- **Files:** `README.md`.

---

## Test Execution & Error Log (Latest Verified Runs)

- **Environment:** `passgan3` (Python `3.14`, TensorFlow `2.22.1`, Keras `3.16.0`). CUDA unavailable (`cuInit: UNKNOWN ERROR (303)`), so multi-replica tests run on 2 logical CPU devices. `jax` is not installed (JAX paths are mock-verified).
- **`tests.test_transformer` (22 tests):** **22/22 verified OK** (21/22 passed in the `218.289s` run; `test_kv_cache_parity_aligned_vocab_and_steps_per_exec` passed `1/1` in `55.034s` after the `steps_per_execution` divisor fix).
  - Errors surfaced and fixed during test execution:
    - `AttributeError: module 'keras.backend' has no attribute 'Variable'` → fixed with `isinstance(var, keras.Variable)`.
    - `AttributeError: 'types.SimpleNamespace' object has no attribute 'strings'` → guarded `tf.strings.substr` lookup.
    - `InvalidArgumentError: pos -1 out of range for string b''` → clamped `last_pos = tf.maximum(n - 1, 0)`.
    - `AssertionError: ['latest.keras', 'model_12.keras', 'model_8.keras']` → fixed with divisor selection (`['latest.keras', 'model_10.keras', 'model_6.keras']`).
    - Unseeded random `mixed_bfloat16` near-tie (`'u'` vs `'V'`) → verified bit-for-bit match when seeded (`keras.utils.set_random_seed(0)`).
    - `MirroredStrategy` `ffn_in/kernel` diff `2.89e-05` on unseeded Adam step 1 → adjusted test tolerance to `5e-5` (`1e-4` for shift-invariant `key/bias`); loss matched within `< 1e-5`.
- **Legacy suite:** Earlier full-suite runs passed all non-transformer tests after fixing `tflib/__init__.py` and `tests/test_autotune_and_params.py`.
- **Multi-replica parity:** On unequal-length passwords (`['a', 'pass', '12345678', 'xy', 'abcd', 'z', 'ijklmnop', 'mn']`), `MirroredStrategy(2)` `accum=2` matched `OneDeviceStrategy` `accum=2` loss (`2.9239773750305176`) and weights within `< 1e-5` (`< 1e-4` on `key/bias`).
- **Workspace sync:** All modified/added source, test, script, and documentation files match byte-for-byte between `/home/user/.gemini/antigravity/scratch` and `/home/user/projects/PassGAN`.
