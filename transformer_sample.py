"""Generate, score, or ordered-enumerate passwords with a Keras 3 Byte-Transformer.

Modes:
1. Default sampling: streaming autoregressive generation with temperature / top-k / top-p / prefix.
2. Exact probability scoring (``--score-file``): outputs ``<log_prob>\\t<password>`` (external
   merge-sorted descending by default, or streamed directly with ``--no-sort``).
3. Ordered beam enumeration (``--enumerate``): outputs highest-probability candidates first.

Output can be directed to a file (default ``gen_passwords.txt``), ``stdout`` (``--stdout`` or
``-o -`` / ``-o stdout``), or ``stderr`` (``--stderr`` or ``-o stderr``). Status logs are
automatically routed to the opposite stream when writing candidates to ``stdout`` or ``stderr``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import heapq
import math
import os
import queue
import sys
import tempfile
import threading
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence, TextIO, Tuple

import numpy as np

import console
import transformer_model as tm

DEFAULT_OUTPUT_PATH = "gen_passwords.txt"
DEFAULT_LOW_MEM_BATCH_SIZE = 64
DEFAULT_SORT_CHUNK_SIZE = 100000
DEFAULT_LOW_MEM_SORT_CHUNK_SIZE = 25000
_MAX_OPEN_MERGE_RUNS = 64


def _classify_output_target(output: Optional[str]) -> Tuple[str, Optional[str]]:
    """Return ``(kind, path)`` where ``kind`` is ``'file'``, ``'stdout'``, or ``'stderr'``."""
    raw = DEFAULT_OUTPUT_PATH if output is None else output
    lower = raw.lower()
    if raw == "-" or lower == "stdout":
        return "stdout", None
    if lower == "stderr":
        return "stderr", None
    return "file", raw


def _resolve_log_stream(args: argparse.Namespace) -> Optional[TextIO]:
    """Keep candidate output stream clean by routing logs to the opposite stream."""
    kind = getattr(args, "output_kind", None)
    if kind is None:
        if getattr(args, "to_stdout", False):
            kind = "stdout"
        elif getattr(args, "to_stderr", False):
            kind = "stderr"
        else:
            kind, _ = _classify_output_target(getattr(args, "output", None))
    if kind == "stdout":
        return sys.stderr
    if kind == "stderr":
        return sys.stdout
    return None


@contextmanager
def _open_output_stream(
    output: str, append: bool = False, output_kind: Optional[str] = None
) -> Iterator[TextIO]:
    """Open output file or yield ``sys.stdout`` / ``sys.stderr`` without closing stdio."""
    kind, path = (output_kind, output) if output_kind in ("stdout", "stderr") else _classify_output_target(output)
    if kind == "stdout":
        yield sys.stdout
        return
    if kind == "stderr":
        yield sys.stderr
        return
    assert path is not None
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as f:
        yield f


def _write_lines(
    path: str,
    lines: Iterable[str],
    append: bool = False,
    output_kind: Optional[str] = None,
    flush: bool = True,
) -> int:
    """Stream lines to file, ``stdout``, or ``stderr`` without buffering all lines in RAM."""
    written = 0
    with _open_output_stream(path, append=append, output_kind=output_kind) as f:
        for line in lines:
            f.write(line + "\n")
            written += 1
        if flush:
            f.flush()
    return written


def _write_sorted_scored_stream(
    scored_iter: Iterable[Tuple[str, float]],
    output: str,
    append: bool = False,
    output_kind: Optional[str] = None,
    chunk_size: int = DEFAULT_SORT_CHUNK_SIZE,
    flush_every: int = 1,
) -> int:
    """Write ``(pw, log_prob)`` pairs sorted descending using bounded-RAM external merge sort."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive (got {chunk_size}).")

    buf: List[Tuple[float, int, str]] = []
    run_paths: List[str] = []
    seq_idx = 0

    def _flush_run(tmp_dir: str) -> None:
        nonlocal buf
        buf.sort(key=lambda item: (-item[0], item[1]))
        run_path = os.path.join(tmp_dir, f"run_{len(run_paths)}.tsv")
        with open(run_path, "w", encoding="utf-8") as rf:
            for lp, idx, pw in buf:
                rf.write(f"{lp:.17g}\t{idx}\t{pw}\n")
        run_paths.append(run_path)
        buf = []

    def _iter_run(run_path: str) -> Iterator[Tuple[float, int, str]]:
        with open(run_path, "r", encoding="utf-8") as rf:
            for line in rf:
                lp_str, idx_str, pw = line.rstrip("\n").split("\t", 2)
                yield (-float(lp_str), int(idx_str), pw)

    def _merge_batch(paths: Sequence[str], out_path: str) -> None:
        gens = [_iter_run(p) for p in paths]
        try:
            with open(out_path, "w", encoding="utf-8") as mf:
                for neg_lp, idx, pw in heapq.merge(*gens):
                    mf.write(f"{-neg_lp:.17g}\t{idx}\t{pw}\n")
        finally:
            for g in gens:
                g.close()

    with tempfile.TemporaryDirectory(prefix="passgan_score_sort_") as tmp_dir:
        for pw, lp in scored_iter:
            buf.append((float(lp), seq_idx, pw))
            seq_idx += 1
            if len(buf) >= chunk_size:
                _flush_run(tmp_dir)

        # Fast path: entire score input fits in one chunk — no temp files touched.
        if not run_paths:
            buf.sort(key=lambda item: (-item[0], item[1]))
            written = 0
            with _open_output_stream(output, append=append, output_kind=output_kind) as out_f:
                for lp, _idx, pw in buf:
                    out_f.write(f"{lp:.6f}\t{pw}\n")
                    written += 1
                    if flush_every > 0 and written % max(1, flush_every * chunk_size) == 0:
                        out_f.flush()
                out_f.flush()
            return written

        if buf:
            _flush_run(tmp_dir)

        # Multi-pass k-way merge caps open file descriptors to _MAX_OPEN_MERGE_RUNS.
        merge_pass = 0
        active_runs = list(run_paths)
        while len(active_runs) > _MAX_OPEN_MERGE_RUNS:
            next_runs: List[str] = []
            for start in range(0, len(active_runs), _MAX_OPEN_MERGE_RUNS):
                group = active_runs[start : start + _MAX_OPEN_MERGE_RUNS]
                if len(group) == 1:
                    next_runs.append(group[0])
                    continue
                merged_path = os.path.join(tmp_dir, f"merge_{merge_pass}_{len(next_runs)}.tsv")
                _merge_batch(group, merged_path)
                for p in group:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
                next_runs.append(merged_path)
            active_runs = next_runs
            merge_pass += 1

        gens = [_iter_run(p) for p in active_runs]
        written = 0
        try:
            with _open_output_stream(output, append=append, output_kind=output_kind) as out_f:
                for neg_lp, _idx, pw in heapq.merge(*gens):
                    out_f.write(f"{-neg_lp:.6f}\t{pw}\n")
                    written += 1
                    if flush_every > 0 and written % max(1, flush_every * 1024) == 0:
                        out_f.flush()
                out_f.flush()
        finally:
            for g in gens:
                g.close()
        return written


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample, score, or ordered-enumerate passwords with a Keras 3 Byte-Transformer."
    )
    io_group = parser.add_argument_group("input / output")
    io_group.add_argument(
        "-m", "--model", required=True,
        help="Path to a trained .keras model file.",
    )
    io_group.add_argument(
        "-c", "--config", default=None,
        help="Optional path to transformer_config.json (auto-detected next to model dir if omitted).",
    )
    io_group.add_argument(
        "-o", "--output", default=None,
        help=(
            f"Output file path, '-' / 'stdout' for stdout, or 'stderr' for stderr "
            f"(default: {DEFAULT_OUTPUT_PATH})."
        ),
    )
    stream_group = io_group.add_mutually_exclusive_group()
    stream_group.add_argument(
        "--stdout", action="store_true", dest="to_stdout",
        help="Write generated/scored output lines to stdout (logs move to stderr).",
    )
    stream_group.add_argument(
        "--stderr", action="store_true", dest="to_stderr",
        help="Write generated/scored output lines to stderr (logs move to stdout).",
    )
    io_group.add_argument(
        "--append", action="store_true",
        help="Append to --output instead of overwriting (file output only).",
    )
    io_group.add_argument(
        "--flush-every", type=int, default=1, dest="flush_every",
        help="Flush the output stream every N batches (default: 1).",
    )

    gen_group = parser.add_argument_group("generation / scoring")
    gen_group.add_argument("-n", "--num-samples", type=int, default=100000, dest="num_samples")
    gen_group.add_argument("-b", "--batch-size", type=int, default=None, dest="batch_size")
    gen_group.add_argument("--temperature", type=float, default=1.0)
    gen_group.add_argument("--top-k", type=int, default=None, dest="top_k")
    gen_group.add_argument("--top-p", type=float, default=None, dest="top_p")
    gen_group.add_argument("--prefix", default="", help="Optional conditioning prefix string.")
    gen_group.add_argument("--min-bytes", type=int, default=1, dest="min_bytes")
    gen_group.add_argument("--allow-invalid-utf8", action="store_true", dest="allow_invalid_utf8")
    gen_group.add_argument("--seed", type=int, default=None)
    gen_group.add_argument(
        "--score-file", default=None, dest="score_file",
        help="Score every password in this file by exact log P(password), sorted descending.",
    )
    gen_group.add_argument(
        "--no-sort", action="store_true", dest="no_sort",
        help="With --score-file, stream scores in input order using O(batch_size) RAM and no temp files.",
    )
    gen_group.add_argument(
        "--sort-chunk-size", type=int, default=None, dest="sort_chunk_size",
        help=(
            f"Max scored entries held in RAM per external-sort run "
            f"(default: {DEFAULT_SORT_CHUNK_SIZE}; {DEFAULT_LOW_MEM_SORT_CHUNK_SIZE} with --low-memory)."
        ),
    )
    gen_group.add_argument(
        "--enumerate", action="store_true", dest="do_enumerate",
        help="Run beam-search ordered enumeration (highest probability first).",
    )
    gen_group.add_argument("--beam-width", type=int, default=None, dest="beam_width")

    rt_group = parser.add_argument_group("runtime & memory")
    rt_group.add_argument(
        "--low-memory", action="store_true", dest="low_memory",
        help=(
            "Conservative memory preset for low-resource hosts "
            "(batch=64, beam=64, sort_chunk=25000, caps threads, disables XLA). "
            "Avoid on GPUs with sufficient VRAM for full speed."
        ),
    )
    rt_group.add_argument(
        "--backend", choices=tm.VALID_BACKENDS, default="auto",
        help="Keras 3 backend: auto (respects KERAS_BACKEND, else tensorflow), tensorflow, or jax.",
    )
    rt_group.add_argument(
        "--device", choices=("auto", "cpu", "gpu"), default="auto",
        help="Execution device override: auto, cpu (hides GPUs to avoid VRAM allocation), or gpu.",
    )
    rt_group.add_argument("--precision", choices=tm.VALID_PRECISIONS, default="auto")
    rt_group.add_argument("--cpu-threads", type=int, default=None, dest="cpu_threads")
    rt_group.add_argument("--inter-op-threads", type=int, default=None, dest="inter_op_threads")
    rt_group.add_argument("--no-flash-attention", action="store_true", dest="no_flash_attention")
    rt_group.add_argument("--no-xla", action="store_true", dest="no_xla")
    rt_group.add_argument(
        "--no-kv-cache", action="store_true", dest="no_kv_cache",
        help="Disable the weight-sharing KV-cache sampler (uses full-window tf.while_loop instead).",
    )

    console.add_log_args(parser)

    args = parser.parse_args(argv)
    if args.to_stdout or args.to_stderr:
        if args.output is not None:
            parser.error("Use either --output or --stdout/--stderr, not both.")
        args.output_kind = "stdout" if args.to_stdout else "stderr"
        args.output = args.output_kind
    else:
        args.output_kind, resolved_path = _classify_output_target(args.output)
        args.output = resolved_path if resolved_path is not None else args.output_kind

    if args.output_kind in ("stdout", "stderr") and args.append:
        parser.error("--append cannot be used with stdout/stderr output.")

    if args.batch_size is None:
        args.batch_size = DEFAULT_LOW_MEM_BATCH_SIZE if args.low_memory else 512
    if args.beam_width is None:
        args.beam_width = 64 if args.low_memory else 256
    if args.sort_chunk_size is None:
        args.sort_chunk_size = (
            DEFAULT_LOW_MEM_SORT_CHUNK_SIZE if args.low_memory else DEFAULT_SORT_CHUNK_SIZE
        )
    if args.low_memory:
        args.no_xla = True
        if args.cpu_threads is None:
            args.cpu_threads = min(4, os.cpu_count() or 1)
        if args.inter_op_threads is None:
            args.inter_op_threads = 2

    if args.score_file and args.do_enumerate:
        parser.error("Use either --score-file or --enumerate, not both.")
    if not os.path.isfile(args.model):
        parser.error(f"Model file not found: {args.model}")
    if args.score_file and not os.path.isfile(args.score_file):
        parser.error(f"Score file not found: {args.score_file}")
    if args.num_samples < 0:
        parser.error("--num-samples must be >= 0.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    if args.flush_every <= 0:
        parser.error("--flush-every must be positive.")
    if args.sort_chunk_size <= 0:
        parser.error("--sort-chunk-size must be positive.")
    if args.cpu_threads is not None and args.cpu_threads <= 0:
        parser.error("--cpu-threads must be positive.")
    if args.inter_op_threads is not None and args.inter_op_threads <= 0:
        parser.error("--inter-op-threads must be positive.")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        parser.error("--temperature must be finite and >= 0.")
    if args.top_k is not None and args.top_k <= 0:
        parser.error("--top-k must be >= 1.")
    if args.top_p is not None and (not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0)):
        parser.error("--top-p must be in (0, 1].")
    if args.beam_width <= 0:
        parser.error("--beam-width must be positive.")
    if args.min_bytes < 0:
        parser.error("--min-bytes must be >= 0.")
    return args


def _resolve_config_path(model_path: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    model_dir = os.path.dirname(os.path.abspath(model_path))
    for candidate in (
        os.path.join(model_dir, "transformer_config.json"),
        os.path.join(os.path.dirname(model_dir), "transformer_config.json"),
    ):
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not locate transformer_config.json next to model; pass --config explicitly."
    )


def _hide_gpus_for_cpu_mode(device: str) -> None:
    if device != "cpu":
        return
    import tensorflow as tf

    set_visible = getattr(getattr(tf, "config", None), "set_visible_devices", None)
    if callable(set_visible):
        try:
            set_visible([], "GPU")
            console.info("Device set to cpu: GPUs hidden to avoid VRAM allocation.", component="runtime")
        except Exception:
            pass


def _log_memory_headroom(config: tm.TransformerConfig, precision: str, component: str) -> None:
    try:
        import psutil  # type: ignore[import-untyped]

        avail_mb = psutil.virtual_memory().available / (1024.0 * 1024.0)
    except Exception:
        return
    est_params = tm.estimate_param_count(config)
    bytes_per_param = 4 if precision == "fp32" else 2
    est_model_mb = (est_params * max(bytes_per_param, 4)) / (1024.0 * 1024.0)
    if avail_mb < est_model_mb * 2.5:
        console.warn(
            f"Low available RAM ({avail_mb:.0f} MiB) relative to model footprint "
            f"(~{est_model_mb:.0f} MiB weights). Consider --low-memory --device cpu and a smaller -b.",
            component=component,
        )
    else:
        console.info(
            f"RAM headroom: {avail_mb:.0f} MiB available (~{est_model_mb:.0f} MiB model weights).",
            component=component,
        )


def _build_pos_logits_runner(model) -> Callable[[Any, Any], Any]:
    """Return ``fn(tokens, pos_idx) -> [B, vocab] float32`` slicing before ``ln_f`` + ``lm_head``.

    Avoids projecting all ``block_size`` positions through the final LayerNorm and float32
    ``lm_head`` when only position ``pos_idx`` is needed (cuts ``12/13`` of head work at
    ``max_password_bytes=12`` and ``64/65`` at ``64``). Falls back cleanly if the model
    does not expose ``ln_f`` and ``lm_head``.
    """
    import keras
    import tensorflow as tf

    try:
        ln_f = model.get_layer("ln_f")
        lm_head = model.get_layer("lm_head")
        if lm_head.input is not ln_f.output and getattr(lm_head.input, "name", object()) != getattr(
            ln_f.output, "name", None
        ):
            raise ValueError("lm_head is not fed directly by ln_f")
        backbone = keras.Model(
            inputs=model.inputs,
            outputs=ln_f.input,
            name="passgan_inference_backbone",
        )
    except Exception:
        def _fallback_pos_logits(tokens, pos_idx):
            return tf.cast(model(tokens, training=False)[:, pos_idx, :], tf.float32)

        _fallback_pos_logits.uses_sliced_head = False  # type: ignore[attr-defined]
        return _fallback_pos_logits

    def _sliced_pos_logits(tokens, pos_idx):
        hidden = backbone(tokens, training=False)
        # Keep rank-3 [B, 1, d_model] so ln_f and lm_head see their built tensor rank.
        h_slice = tf.slice(hidden, tf.stack([0, pos_idx, 0]), [-1, 1, -1])
        return tf.cast(lm_head(ln_f(h_slice))[:, 0, :], tf.float32)

    _sliced_pos_logits.uses_sliced_head = True  # type: ignore[attr-defined]
    return _sliced_pos_logits


def _make_keras_logits_fn(
    model,
    block_size: int,
    jit_compile: bool = True,
    pos_logits_fn: Optional[Callable[[Any, Any], Any]] = None,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray, int], np.ndarray]]:
    import keras

    if tm._active_keras_backend(keras) != "tensorflow":
        def _predict_generic(tokens_np: np.ndarray) -> np.ndarray:
            return np.asarray(model(tokens_np, training=False))

        def _predict_step_generic(tokens_np: np.ndarray, pos_idx: int) -> np.ndarray:
            return np.asarray(model(tokens_np, training=False)[:, pos_idx, :], dtype=np.float32)

        return _predict_generic, _predict_step_generic

    import tensorflow as tf

    step_fn = pos_logits_fn if pos_logits_fn is not None else _build_pos_logits_runner(model)

    # Fixed input_signature prevents graph retracing & memory growth across partial/backoff batches.
    @tf.function(
        input_signature=[tf.TensorSpec(shape=(None, block_size), dtype=tf.int32)],
        jit_compile=bool(jit_compile),
    )
    def _forward(tokens):
        return model(tokens, training=False)

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=(None, block_size), dtype=tf.int32),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ],
        jit_compile=bool(jit_compile),
    )
    def _forward_step(tokens, pos_idx):
        return step_fn(tokens, pos_idx)

    def _predict(tokens_np: np.ndarray) -> np.ndarray:
        return np.asarray(_forward(tf.convert_to_tensor(tokens_np, dtype=tf.int32)))

    def _predict_step(tokens_np: np.ndarray, pos_idx: int) -> np.ndarray:
        return np.asarray(
            _forward_step(
                tf.convert_to_tensor(tokens_np, dtype=tf.int32),
                tf.constant(pos_idx, dtype=tf.int32),
            )
        )

    return _predict, _predict_step


@contextmanager
def _open_raw_output_writer(
    output: str, append: bool = False, output_kind: Optional[str] = None
) -> Iterator[Tuple[Any, bool]]:
    """Yield ``(handle, is_binary)`` so sampling writes raw UTF-8/ASCII bytes when possible."""
    kind, path = (
        (output_kind, output) if output_kind in ("stdout", "stderr") else _classify_output_target(output)
    )
    if kind in ("stdout", "stderr"):
        stream = sys.stdout if kind == "stdout" else sys.stderr
        buf = getattr(stream, "buffer", None)
        if buf is not None:
            yield buf, True
        else:
            yield stream, False
        return
    assert path is not None
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    mode = "ab" if append else "wb"
    with open(path, mode) as f:
        yield f, True


def _write_raw_lines(handle: Any, is_binary: bool, raw_lines: Sequence[bytes]) -> None:
    if not raw_lines:
        return
    payload = b"\n".join(raw_lines) + b"\n"
    if is_binary:
        handle.write(payload)
    else:
        handle.write(payload.decode("utf-8"))


def _make_keras_batch_scorer(
    model, tokenizer: tm.ByteTokenizer, jit_compile: bool = True
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Compile exact sequence ``log P(password)`` reduction on GPU (returns ``[B]`` floats)."""
    import tensorflow as tf

    block_size = tokenizer.block_size
    vocab_size = int(
        getattr(model, "output_shape", [None, None, tokenizer.vocab_size])[-1]
        or tokenizer.vocab_size
    )
    pad_id = int(tokenizer.pad_id)
    bos_id = int(tokenizer.bos_id)
    eos_id = int(tokenizer.eos_id)
    # Use a valid non-masked token ID at padded positions so masked_lp * 0.0 never yields NaN.
    safe_filler = next(
        i for i in range(vocab_size) if i not in (pad_id, bos_id) and i < tm.BYTE_VOCAB_SIZE
    )
    tok_ids = tf.range(vocab_size, dtype=tf.int32)[None, None, :]
    is_valid_byte = tok_ids < tm.BYTE_VOCAB_SIZE
    is_eos = tf.equal(tok_ids, eos_id)
    invalid_mask = tf.logical_or(
        tf.logical_not(tf.logical_or(is_valid_byte, is_eos)),
        tf.logical_or(tf.equal(tok_ids, pad_id), tf.equal(tok_ids, bos_id)),
    )
    neg_inf = tf.constant(-float("inf"), dtype=tf.float32)

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=(None, block_size), dtype=tf.int32),
            tf.TensorSpec(shape=(None, block_size), dtype=tf.int32),
            tf.TensorSpec(shape=(None, block_size), dtype=tf.float32),
        ],
        jit_compile=bool(jit_compile),
    )
    def _score_batch(x, y, weights):
        logits = tf.cast(model(x, training=False), tf.float32)
        masked_logits = tf.where(invalid_mask, neg_inf, logits)
        log_probs = tf.nn.log_softmax(masked_logits, axis=-1)
        safe_y = tf.where(weights > 0.0, y, tf.fill(tf.shape(y), tf.cast(safe_filler, tf.int32)))
        tok_lp = tf.gather(log_probs, safe_y, axis=-1, batch_dims=2)
        return tf.reduce_sum(tok_lp * weights, axis=-1)

    def _run(x_np: np.ndarray, y_np: np.ndarray, w_np: np.ndarray) -> np.ndarray:
        out = _score_batch(
            tf.convert_to_tensor(x_np, dtype=tf.int32),
            tf.convert_to_tensor(y_np, dtype=tf.int32),
            tf.convert_to_tensor(w_np, dtype=tf.float32),
        )
        return out.numpy()

    return _run


def _run_async_batch_sampling(
    sample_batch_fn: Callable[[int, Tuple[int, int]], Tuple[np.ndarray, np.ndarray]],
    tokenizer: tm.ByteTokenizer,
    args: argparse.Namespace,
    output_kind: str,
    flush_every: int,
    reporter: console.ProgressReporter,
) -> int:
    """Overlap GPU batch N+1 generation with CPU byte decoding and binary write of batch N.

    Uses a bounded 1-slot queue so peak memory stays ``O(2 * batch_size)`` while preserving
    exact ``num_samples``, OOM batch-size halving, empty-batch guards, and error propagation.
    """
    num_samples = args.num_samples
    if num_samples == 0:
        return 0

    strict_utf8 = not args.allow_invalid_utf8
    min_bytes = args.min_bytes
    rng = np.random.default_rng(args.seed)
    active_batch_size = args.batch_size
    max_empty_batches = 16

    work_q: "queue.Queue[Optional[Tuple[np.ndarray, np.ndarray]]]" = queue.Queue(maxsize=1)
    lock = threading.Lock()
    cond = threading.Condition(lock)
    state: dict[str, Any] = {
        "written": 0,
        "accounted_cap": 0,
        "empty": 0,
        "batches": 0,
        "error": None,
        "stop": False,
    }

    def _writer_loop(handle: Any, is_binary: bool) -> None:
        try:
            while True:
                item = work_q.get()
                if item is None:
                    break
                seqs_np, lens_np = item
                with lock:
                    if state["stop"]:
                        continue
                    remaining = num_samples - state["written"]
                raw_lines = tm._encode_generated_batch_bytes(
                    seqs_np,
                    lens_np,
                    min_bytes=min_bytes,
                    strict_utf8=strict_utf8,
                    remaining=remaining,
                )
                if raw_lines:
                    _write_raw_lines(handle, is_binary, raw_lines)
                with lock:
                    state["accounted_cap"] += int(seqs_np.shape[0])
                    if raw_lines:
                        state["written"] += len(raw_lines)
                        state["empty"] = 0
                        state["batches"] += 1
                        batches_now = state["batches"]
                    else:
                        batches_now = state["batches"]
                        state["empty"] += 1
                        if state["empty"] >= max_empty_batches:
                            state["error"] = RuntimeError(
                                "Sampling produced no valid UTF-8 candidates across "
                                f"{max_empty_batches} consecutive batches (pass --allow-invalid-utf8 "
                                "or check model training/temperature)."
                            )
                            state["stop"] = True
                    written_now = state["written"]
                    cond.notify_all()
                if raw_lines and batches_now % flush_every == 0:
                    handle.flush()
                reporter.maybe_report(written_now)
            handle.flush()
        except BaseException as exc:
            with lock:
                if state["error"] is None:
                    state["error"] = exc
                state["stop"] = True
                cond.notify_all()

    with _open_raw_output_writer(args.output, append=args.append, output_kind=output_kind) as (
        handle,
        is_binary,
    ):
        worker = threading.Thread(
            target=_writer_loop, args=(handle, is_binary), name="passgan_sample_writer", daemon=True
        )
        worker.start()
        submitted_cap = 0
        try:
            while True:
                with lock:
                    if state["error"] is not None:
                        raise state["error"]
                    while True:
                        inflight = submitted_cap - state["accounted_cap"]
                        if state["error"] is not None:
                            raise state["error"]
                        if state["written"] >= num_samples:
                            break
                        if inflight > 0 and state["written"] + inflight >= num_samples:
                            cond.wait()
                            continue
                        break
                    if state["written"] >= num_samples:
                        break
                    cur_bsz = min(
                        active_batch_size,
                        max(1, num_samples - state["written"] - (submitted_cap - state["accounted_cap"])),
                    )

                seed_pair = (
                    int(rng.integers(0, 2**31 - 1)),
                    int(rng.integers(0, 2**31 - 1)),
                )
                try:
                    seqs_raw, lens_raw = sample_batch_fn(cur_bsz, seed_pair)
                    seqs_np = np.asarray(seqs_raw, dtype=np.int32)
                    lens_np = np.asarray(lens_raw, dtype=np.int32)
                except Exception as exc:
                    if cur_bsz > 1 and tm._is_oom_error(exc):
                        new_bsz = max(1, cur_bsz // 2)
                        console.warn(
                            f"Out of memory at batch_size={cur_bsz}; retrying with batch_size={new_bsz}.",
                            component="sample",
                        )
                        active_batch_size = new_bsz
                        continue
                    raise

                while True:
                    with lock:
                        if state["error"] is not None:
                            raise state["error"]
                    try:
                        work_q.put((seqs_np, lens_np), timeout=0.05)
                        submitted_cap += int(seqs_np.shape[0])
                        break
                    except queue.Full:
                        continue
        finally:
            while True:
                try:
                    work_q.put(None, timeout=0.05)
                    break
                except queue.Full:
                    if not worker.is_alive():
                        break
            worker.join()
        with lock:
            if state["error"] is not None:
                raise state["error"]
            return int(state["written"])


def _sample_tokens_tf(
    step_logits,
    pos,
    cur_bsz,
    batch_seed,
    *,
    pad_id: int,
    bos_id: int,
    eos_id: int,
    min_bytes_i: int,
    temp_f: float,
    use_top_k: bool,
    use_top_p: bool,
    top_k_i: int,
    top_p_f: float,
    vocab_size: int,
    neg_inf,
):
    import tensorflow as tf

    vocab = tf.shape(step_logits)[1]
    tok_ids = tf.range(vocab, dtype=tf.int32)[None, :]
    # Mask PAD, BOS, any aligned-vocab padding rows (>= 256 except EOS), and EOS before min_bytes.
    is_valid_byte = tok_ids < tm.BYTE_VOCAB_SIZE
    is_eos = tf.equal(tok_ids, eos_id)
    invalid = tf.logical_or(
        tf.logical_not(tf.logical_or(is_valid_byte, is_eos)),
        tf.logical_or(tf.equal(tok_ids, pad_id), tf.equal(tok_ids, bos_id)),
    )
    block_eos = tf.logical_and(pos - 1 < min_bytes_i, is_eos)
    step_logits = tf.where(tf.logical_or(invalid, block_eos), neg_inf, step_logits)

    if temp_f == 0.0:
        return tf.argmax(step_logits, axis=-1, output_type=tf.int32)

    scaled = step_logits / tf.constant(temp_f, dtype=tf.float32)
    step_seed = tf.stack([batch_seed[0], batch_seed[1] + pos])

    if use_top_p:
        # Compile-time Python int k is required for XLA jit_compile=True.
        k_sort = top_k_i if use_top_k else vocab_size
        sorted_logits, sorted_idx = tf.math.top_k(scaled, k=k_sort, sorted=True)
        sorted_probs = tf.nn.softmax(sorted_logits, axis=-1)
        cum_probs = tf.cumsum(sorted_probs, axis=-1)
        drop = cum_probs > tf.constant(top_p_f, dtype=tf.float32)
        zeros_col = tf.zeros([cur_bsz, 1], dtype=tf.bool)
        drop = tf.concat([zeros_col, drop[:, :-1]], axis=1)
        masked_sorted = tf.where(drop, neg_inf, sorted_logits)
        has_fin = tf.reduce_any(tf.math.is_finite(masked_sorted), axis=-1)
        safe_logits = tf.where(has_fin[:, None], masked_sorted, tf.zeros_like(masked_sorted))
        pick = tf.random.stateless_categorical(
            safe_logits, num_samples=1, seed=step_seed, dtype=tf.int32
        )[:, 0]
        gathered = tf.gather(sorted_idx, pick, batch_dims=1)
        return tf.where(has_fin, gathered, tf.cast(eos_id, tf.int32))

    if use_top_k:
        top_vals, _ = tf.math.top_k(scaled, k=top_k_i, sorted=False)
        kth = tf.reduce_min(top_vals, axis=-1, keepdims=True)
        scaled = tf.where(scaled >= kth, scaled, neg_inf)
    has_fin = tf.reduce_any(tf.math.is_finite(scaled), axis=-1)
    safe_logits = tf.where(has_fin[:, None], scaled, tf.zeros_like(scaled))
    sampled = tf.random.stateless_categorical(
        safe_logits, num_samples=1, seed=step_seed, dtype=tf.int32
    )[:, 0]
    return tf.where(has_fin, sampled, tf.cast(eos_id, tf.int32))


def _make_keras_kv_batch_sampler(
    model,
    tokenizer: tm.ByteTokenizer,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    prefix: str,
    min_bytes: int,
    jit_compile: bool = True,
) -> Optional[Callable[[int, Tuple[int, int]], Tuple[np.ndarray, np.ndarray]]]:
    """Build a weight-sharing KV-cache autoregressive batch sampler on TF/XLA.

    Reads the existing ``token_embedding``, ``position_embedding``, ``block_*``, ``ln_f``,
    and ``lm_head`` weights directly (no retraining or checkpoint format change) and fuses
    Q/K/V projections into a single matmul per layer, cutting decode FLOPs by ``~13x`` at
    ``max_password_bytes=12`` (``~33x`` at ``32``, ``~65x`` at ``64``). Returns ``None``
    if the model layout does not expose the expected Transformer layers.
    """
    import keras
    import tensorflow as tf

    if tm._active_keras_backend(keras) != "tensorflow":
        return None

    try:
        tok_emb_layer = model.get_layer("token_embedding")
        pos_emb_layer = model.get_layer("position_embedding")
        ln_f_layer = model.get_layer("ln_f")
        lm_head_layer = model.get_layer("lm_head")
        blocks = []
        idx = 0
        while True:
            try:
                blocks.append(model.get_layer(f"block_{idx}"))
                idx += 1
            except ValueError:
                break
        if not blocks:
            return None
        if lm_head_layer.input is not ln_f_layer.output and getattr(
            lm_head_layer.input, "name", object()
        ) != getattr(ln_f_layer.output, "name", None):
            return None
        blk0 = blocks[0]
        d_model = int(blk0.d_model)
        n_heads = int(blk0.n_heads)
        head_dim = d_model // n_heads
        blk0_policy = getattr(blk0, "dtype_policy", None)
        compute_dtype_name = getattr(blk0_policy, "compute_dtype", "float32") or "float32"
        compute_dtype = tf.as_dtype(compute_dtype_name)

        tok_emb_w = tf.cast(tok_emb_layer.embeddings, compute_dtype)
        pos_emb_w = tf.cast(pos_emb_layer.pos_emb.embeddings, compute_dtype)

        layer_weights = []
        for blk in blocks:
            mha = blk.attn
            qd, kd, vd, od = (
                mha._query_dense,
                mha._key_dense,
                mha._value_dense,
                mha._output_dense,
            )
            q_w = tf.reshape(qd.kernel, [d_model, n_heads * head_dim])
            k_w = tf.reshape(kd.kernel, [d_model, n_heads * head_dim])
            v_w = tf.reshape(vd.kernel, [d_model, n_heads * head_dim])
            qkv_w = tf.cast(tf.concat([q_w, k_w, v_w], axis=1), compute_dtype)
            if qd.bias is not None or kd.bias is not None or vd.bias is not None:
                qb = tf.reshape(qd.bias, [n_heads * head_dim]) if qd.bias is not None else tf.zeros([n_heads * head_dim], dtype=qd.kernel.dtype)
                kb = tf.reshape(kd.bias, [n_heads * head_dim]) if kd.bias is not None else tf.zeros([n_heads * head_dim], dtype=kd.kernel.dtype)
                vb = tf.reshape(vd.bias, [n_heads * head_dim]) if vd.bias is not None else tf.zeros([n_heads * head_dim], dtype=vd.kernel.dtype)
                qkv_b = tf.cast(tf.concat([qb, kb, vb], axis=0), compute_dtype)
            else:
                qkv_b = None
            o_w = tf.cast(tf.reshape(od.kernel, [n_heads * head_dim, d_model]), compute_dtype)
            o_b = tf.cast(od.bias, compute_dtype) if od.bias is not None else None
            ff1_w = tf.cast(blk.ffn_in.kernel, compute_dtype)
            ff1_b = tf.cast(blk.ffn_in.bias, compute_dtype) if blk.ffn_in.bias is not None else None
            ff2_w = tf.cast(blk.ffn_out.kernel, compute_dtype)
            ff2_b = tf.cast(blk.ffn_out.bias, compute_dtype) if blk.ffn_out.bias is not None else None
            act = str(getattr(blk, "activation", "gelu"))
            if act not in ("gelu", "silu", "relu"):
                return None
            layer_weights.append(
                (
                    tf.cast(blk.ln1.gamma, tf.float32) if blk.ln1.gamma is not None else None,
                    tf.cast(blk.ln1.beta, tf.float32) if blk.ln1.beta is not None else None,
                    float(blk.ln1.epsilon),
                    qkv_w,
                    qkv_b,
                    float(mha._inverse_sqrt_key_dim),
                    o_w,
                    o_b,
                    tf.cast(blk.ln2.gamma, tf.float32) if blk.ln2.gamma is not None else None,
                    tf.cast(blk.ln2.beta, tf.float32) if blk.ln2.beta is not None else None,
                    float(blk.ln2.epsilon),
                    ff1_w,
                    ff1_b,
                    act,
                    ff2_w,
                    ff2_b,
                )
            )

        lnf_g = tf.cast(ln_f_layer.gamma, tf.float32) if ln_f_layer.gamma is not None else None
        lnf_b = tf.cast(ln_f_layer.beta, tf.float32) if ln_f_layer.beta is not None else None
        lnf_eps = float(ln_f_layer.epsilon)
        lm_w = tf.cast(lm_head_layer.kernel, tf.float32)
        lm_b = tf.cast(lm_head_layer.bias, tf.float32) if lm_head_layer.bias is not None else None
        vocab_size = int(lm_w.shape[-1])
    except Exception:
        return None

    n_layers = len(layer_weights)
    block_size = tokenizer.block_size
    prefix_tokens = tokenizer.encode_prefix(prefix)
    prefix_len = len(prefix_tokens)
    pad_id = int(tokenizer.pad_id)
    padded_prefix = prefix_tokens + [pad_id] * (block_size - prefix_len)
    prefix_const = tf.constant(padded_prefix, dtype=tf.int32)
    bos_id = int(tokenizer.bos_id)
    eos_id = int(tokenizer.eos_id)
    min_bytes_i = int(min_bytes)
    temp_f = float(temperature)
    use_top_k = top_k is not None and 0 < int(top_k) < vocab_size
    use_top_p = top_p is not None and 0.0 < top_p < 1.0
    top_k_i = min(vocab_size, int(top_k)) if top_k is not None else vocab_size
    top_p_f = float(top_p) if top_p is not None else 1.0
    pos_range = tf.range(block_size, dtype=tf.int32)[None, :]
    kv_write_range = tf.range(block_size, dtype=tf.int32)[None, None, :, None]
    kv_score_range = tf.range(block_size, dtype=tf.int32)[None, None, None, :]
    neg_inf = tf.constant(-float("inf"), dtype=tf.float32)

    def _layer_norm(x, gamma, beta, eps, out_dtype):
        xf = tf.cast(x, tf.float32)
        mean, var = tf.nn.moments(xf, axes=[-1], keepdims=True)
        norm = (xf - mean) * tf.math.rsqrt(var + eps)
        if gamma is not None:
            norm = norm * gamma
        if beta is not None:
            norm = norm + beta
        return tf.cast(norm, out_dtype)

    def _kv_step(cur_bsz, tok_ids, pos_idx, k_caches, v_caches):
        x = tf.gather(tok_emb_w, tok_ids) + tf.gather(pos_emb_w, pos_idx)
        write_mask = tf.equal(kv_write_range, pos_idx)
        valid_mask = kv_score_range <= pos_idx
        new_ks = []
        new_vs = []
        for i in range(n_layers):
            (
                ln1_g, ln1_b, ln1_eps, qkv_w, qkv_b, scale, o_w, o_b,
                ln2_g, ln2_b, ln2_eps, ff1_w, ff1_b, act, ff2_w, ff2_b,
            ) = layer_weights[i]
            h = _layer_norm(x, ln1_g, ln1_b, ln1_eps, compute_dtype)
            qkv = tf.matmul(h, qkv_w)
            if qkv_b is not None:
                qkv = qkv + qkv_b
            q, k_new, v_new = tf.split(qkv, 3, axis=-1)
            q = tf.reshape(q, [cur_bsz, n_heads, 1, head_dim])
            k_new = tf.reshape(k_new, [cur_bsz, n_heads, 1, head_dim])
            v_new = tf.reshape(v_new, [cur_bsz, n_heads, 1, head_dim])
            k_c = tf.where(write_mask, k_new, k_caches[i])
            v_c = tf.where(write_mask, v_new, v_caches[i])
            scores = tf.cast(tf.matmul(q, k_c, transpose_b=True), tf.float32) * scale
            scores = tf.where(valid_mask, scores, neg_inf)
            probs = tf.cast(tf.nn.softmax(scores, axis=-1), compute_dtype)
            ctx = tf.reshape(tf.matmul(probs, v_c), [cur_bsz, n_heads * head_dim])
            attn_out = tf.matmul(ctx, o_w)
            if o_b is not None:
                attn_out = attn_out + o_b
            x = x + attn_out

            h2 = _layer_norm(x, ln2_g, ln2_b, ln2_eps, compute_dtype)
            ff = tf.matmul(h2, ff1_w)
            if ff1_b is not None:
                ff = ff + ff1_b
            if act == "gelu":
                ff = tf.nn.gelu(ff, approximate=False)
            elif act == "silu":
                ff = tf.nn.silu(ff)
            else:
                ff = tf.nn.relu(ff)
            ff = tf.matmul(ff, ff2_w)
            if ff2_b is not None:
                ff = ff + ff2_b
            x = x + ff
            new_ks.append(k_c)
            new_vs.append(v_c)

        x_f = _layer_norm(x, lnf_g, lnf_b, lnf_eps, tf.float32)
        logits = tf.matmul(x_f, lm_w)
        if lm_b is not None:
            logits = logits + lm_b
        return logits, tuple(new_ks), tuple(new_vs)

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=(), dtype=tf.int32),
            tf.TensorSpec(shape=(2,), dtype=tf.int32),
        ],
        jit_compile=bool(jit_compile),
    )
    def _kv_sample_loop(cur_bsz, batch_seed):
        seqs = tf.tile(prefix_const[None, :], [cur_bsz, 1])
        finished = tf.zeros([cur_bsz], dtype=tf.bool)
        gen_lens = tf.fill([cur_bsz], tf.cast(prefix_len, tf.int32))
        zeros_cache = tf.zeros([cur_bsz, n_heads, block_size, head_dim], dtype=compute_dtype)
        k_caches = tuple(zeros_cache for _ in range(n_layers))
        v_caches = tuple(zeros_cache for _ in range(n_layers))

        # Prefill prefix tokens [BOS, p_0, ...], keeping the logits emitted by the last token.
        step_logits = tf.zeros([cur_bsz, vocab_size], dtype=tf.float32)
        for p_idx in range(prefix_len):
            p_tok = tf.fill([cur_bsz], tf.cast(prefix_tokens[p_idx], tf.int32))
            step_logits, k_caches, v_caches = _kv_step(
                cur_bsz, p_tok, tf.constant(p_idx, dtype=tf.int32), k_caches, v_caches
            )

        pos0 = tf.constant(prefix_len, dtype=tf.int32)

        def _cond(pos, _s, fin, _gl, _lg, *_caches):
            return tf.logical_and(pos < block_size, tf.logical_not(tf.reduce_all(fin)))

        def _body(pos, s, fin, gl, lg, *caches):
            ks = caches[:n_layers]
            vs = caches[n_layers:]
            next_toks = _sample_tokens_tf(
                lg,
                pos,
                cur_bsz,
                batch_seed,
                pad_id=pad_id,
                bos_id=bos_id,
                eos_id=eos_id,
                min_bytes_i=min_bytes_i,
                temp_f=temp_f,
                use_top_k=use_top_k,
                use_top_p=use_top_p,
                top_k_i=top_k_i,
                top_p_f=top_p_f,
                vocab_size=vocab_size,
                neg_inf=neg_inf,
            )
            active = tf.logical_not(fin)
            hit_eos = tf.logical_and(active, tf.equal(next_toks, eos_id))
            write_mask = tf.logical_and(active, tf.logical_not(hit_eos))
            write_col = tf.logical_and(write_mask[:, None], tf.equal(pos_range, pos))
            s = tf.where(write_col, next_toks[:, None], s)
            gl = tf.where(write_mask, pos + 1, gl)
            fin = tf.logical_or(fin, hit_eos)

            need_next = tf.logical_and(pos + 1 < block_size, tf.logical_not(tf.reduce_all(fin)))
            next_lg, next_ks, next_vs = tf.cond(
                need_next,
                lambda: _kv_step(cur_bsz, next_toks, pos, ks, vs),
                lambda: (lg, ks, vs),
            )
            return (pos + 1, s, fin, gl, next_lg, *next_ks, *next_vs)

        final_state = tf.while_loop(
            _cond,
            _body,
            (pos0, seqs, finished, gen_lens, step_logits, *k_caches, *v_caches),
        )
        return final_state[1], final_state[3]

    def _run_batch(cur_bsz: int, seed_pair: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        seqs_t, lens_t = _kv_sample_loop(
            tf.constant(cur_bsz, dtype=tf.int32),
            tf.constant([seed_pair[0], seed_pair[1]], dtype=tf.int32),
        )
        return seqs_t.numpy(), lens_t.numpy()

    _run_batch.uses_kv_cache = True  # type: ignore[attr-defined]
    return _run_batch


def _make_keras_batch_sampler(
    model,
    tokenizer: tm.ByteTokenizer,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    prefix: str,
    min_bytes: int,
    jit_compile: bool = True,
    pos_logits_fn: Optional[Callable[[Any, Any], Any]] = None,
) -> Optional[Callable[[int, Tuple[int, int]], Tuple[np.ndarray, np.ndarray]]]:
    """Compile an on-GPU autoregressive batch sampling loop returning ``(seqs, gen_lens)``.

    Eliminates per-token Python/GPU synchronization, per-token PCIe copies, and
    per-row CPU sampling overhead, and slices hidden states before ``ln_f`` + ``lm_head``.
    """
    import keras

    if tm._active_keras_backend(keras) != "tensorflow":
        return None
    import tensorflow as tf

    step_fn = pos_logits_fn if pos_logits_fn is not None else _build_pos_logits_runner(model)
    block_size = tokenizer.block_size
    vocab_size = int(getattr(model, "output_shape", [None, None, tokenizer.vocab_size])[-1] or tokenizer.vocab_size)
    prefix_tokens = tokenizer.encode_prefix(prefix)
    prefix_len = len(prefix_tokens)
    pad_id = int(tokenizer.pad_id)
    padded_prefix = prefix_tokens + [pad_id] * (block_size - prefix_len)
    prefix_const = tf.constant(padded_prefix, dtype=tf.int32)
    bos_id = int(tokenizer.bos_id)
    eos_id = int(tokenizer.eos_id)
    min_bytes_i = int(min_bytes)
    temp_f = float(temperature)
    use_top_k = top_k is not None and 0 < int(top_k) < vocab_size
    use_top_p = top_p is not None and 0.0 < top_p < 1.0
    top_k_i = min(vocab_size, int(top_k)) if top_k is not None else vocab_size
    top_p_f = float(top_p) if top_p is not None else 1.0
    pos_range = tf.range(block_size, dtype=tf.int32)[None, :]
    neg_inf = tf.constant(-float("inf"), dtype=tf.float32)

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=(), dtype=tf.int32),
            tf.TensorSpec(shape=(2,), dtype=tf.int32),
        ],
        jit_compile=bool(jit_compile),
    )
    def _sample_loop(cur_bsz, batch_seed):
        seqs = tf.tile(prefix_const[None, :], [cur_bsz, 1])
        finished = tf.zeros([cur_bsz], dtype=tf.bool)
        gen_lens = tf.fill([cur_bsz], tf.cast(prefix_len, tf.int32))
        pos0 = tf.constant(prefix_len, dtype=tf.int32)

        def _cond(pos, _s, fin, _gl):
            return tf.logical_and(pos < block_size, tf.logical_not(tf.reduce_all(fin)))

        def _body(pos, s, fin, gl):
            step_logits = step_fn(s, pos - 1)
            next_toks = _sample_tokens_tf(
                step_logits,
                pos,
                cur_bsz,
                batch_seed,
                pad_id=pad_id,
                bos_id=bos_id,
                eos_id=eos_id,
                min_bytes_i=min_bytes_i,
                temp_f=temp_f,
                use_top_k=use_top_k,
                use_top_p=use_top_p,
                top_k_i=top_k_i,
                top_p_f=top_p_f,
                vocab_size=vocab_size,
                neg_inf=neg_inf,
            )

            active = tf.logical_not(fin)
            hit_eos = tf.logical_and(active, tf.equal(next_toks, eos_id))
            write_mask = tf.logical_and(active, tf.logical_not(hit_eos))
            write_col = tf.logical_and(write_mask[:, None], tf.equal(pos_range, pos))
            s = tf.where(write_col, next_toks[:, None], s)
            gl = tf.where(write_mask, pos + 1, gl)
            fin = tf.logical_or(fin, hit_eos)
            return pos + 1, s, fin, gl

        _p, final_seqs, _f, final_lens = tf.while_loop(
            _cond, _body, [pos0, seqs, finished, gen_lens]
        )
        return final_seqs, final_lens

    def _run_batch(cur_bsz: int, seed_pair: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        seqs_t, lens_t = _sample_loop(
            tf.constant(cur_bsz, dtype=tf.int32),
            tf.constant([seed_pair[0], seed_pair[1]], dtype=tf.int32),
        )
        return seqs_t.numpy(), lens_t.numpy()

    return _run_batch


def run(args: argparse.Namespace) -> None:
    cfg_path = _resolve_config_path(args.model, args.config)
    config = tm.TransformerConfig.load_json(cfg_path)
    tokenizer = tm.ByteTokenizer(
        max_password_bytes=config.max_password_bytes,
        pad_id=config.pad_id,
        bos_id=config.bos_id,
        eos_id=config.eos_id,
    )
    output_kind = getattr(args, "output_kind", _classify_output_target(args.output)[0])
    flush_every = getattr(args, "flush_every", 1)
    low_memory = getattr(args, "low_memory", False)
    sort_chunk_size = getattr(args, "sort_chunk_size", DEFAULT_SORT_CHUNK_SIZE)
    no_sort = getattr(args, "no_sort", False)

    console.get_logger().banner(
        "PassGAN Keras 3 Byte-Transformer Inference",
        f"model={args.model} | max_bytes={config.max_password_bytes} | "
        f"batch={args.batch_size} | out={args.output} | low_mem={low_memory}",
    )
    device = getattr(args, "device", "auto")
    selected_backend = tm.configure_keras_backend(getattr(args, "backend", "auto"))
    _log_memory_headroom(config, args.precision, component="sample")
    if selected_backend != "jax":
        _hide_gpus_for_cpu_mode(device)
    runtime_info = tm.configure_runtime(
        precision=args.precision,
        flash_attention=not args.no_flash_attention,
        xla_jit=not args.no_xla,
        cpu_threads=getattr(args, "cpu_threads", None),
        inter_op_threads=getattr(args, "inter_op_threads", None),
    )
    if low_memory and device != "cpu" and runtime_info.get("num_gpus", 0) > 0:
        console.warn(
            "--low-memory disables XLA and caps batch_size=64, which reduces GPU sampling speed. "
            "On GPUs with enough VRAM, omit --low-memory and tune -b directly.",
            component="sample",
        )
    model = tm.load_transformer_model(args.model)
    logits_fn, step_logits_fn = _make_keras_logits_fn(
        model, block_size=config.block_size, jit_compile=not args.no_xla
    )

    if args.score_file:
        mode_desc = "streaming unsorted" if no_sort else f"external sort chunk={sort_chunk_size:,}"
        console.task(
            f"Scoring candidates from {args.score_file} by exact log P ({mode_desc})...",
            component="score",
        )
        score_batch_fn = _make_keras_batch_scorer(
            model, tokenizer, jit_compile=not args.no_xla
        )
        scored_iter = tm.iter_scored_passwords(
            logits_fn,
            tokenizer,
            tm.iter_password_lines([args.score_file]),
            batch_size=args.batch_size,
            adaptive_batch=True,
            score_batch_fn=score_batch_fn,
        )
        if no_sort:
            written = 0
            batches = 0
            with _open_output_stream(args.output, append=args.append, output_kind=output_kind) as out_f:
                for pw, lp in scored_iter:
                    out_f.write(f"{lp:.6f}\t{pw}\n")
                    written += 1
                    if written % args.batch_size == 0:
                        batches += 1
                        if batches % flush_every == 0:
                            out_f.flush()
                out_f.flush()
        else:
            written = _write_sorted_scored_stream(
                scored_iter,
                args.output,
                append=args.append,
                output_kind=output_kind,
                chunk_size=sort_chunk_size,
                flush_every=flush_every,
            )
        console.ok(f"Wrote {written:,} scored passwords to {args.output}", component="score")
        return

    if args.do_enumerate:
        console.task(
            f"Enumerating top {args.num_samples:,} passwords "
            f"(beam_width={args.beam_width}, batch={args.batch_size})...",
            component="enum",
        )
        enum_results = tm.enumerate_top_k(
            logits_fn,
            tokenizer,
            max_candidates=args.num_samples,
            beam_width=args.beam_width,
            prefix=args.prefix,
            min_bytes=args.min_bytes,
            strict_utf8=not args.allow_invalid_utf8,
            batch_size=args.batch_size,
            step_logits_fn=step_logits_fn,
            adaptive_batch=True,
        )
        written = _write_lines(
            args.output,
            (f"{lp:.6f}\t{pw}" for pw, lp in enum_results),
            append=args.append,
            output_kind=output_kind,
        )
        console.ok(f"Wrote {written:,} ordered candidates to {args.output}", component="enum")
        return

    reporter = console.ProgressReporter(
        label="Sampling", total=args.num_samples, unit="pw", interval_seconds=1.0, component="sample"
    )
    sample_batch_fn = None
    if args.num_samples > 0:
        if not getattr(args, "no_kv_cache", False):
            sample_batch_fn = _make_keras_kv_batch_sampler(
                model,
                tokenizer,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                prefix=args.prefix,
                min_bytes=args.min_bytes,
                jit_compile=not args.no_xla,
            )
            if sample_batch_fn is not None:
                console.info(
                    "KV-cache autoregressive sampler enabled (fused QKV, weight-sharing).",
                    component="sample",
                )
        if sample_batch_fn is None:
            sample_batch_fn = _make_keras_batch_sampler(
                model,
                tokenizer,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                prefix=args.prefix,
                min_bytes=args.min_bytes,
                jit_compile=not args.no_xla,
            )
    if sample_batch_fn is not None:
        written = _run_async_batch_sampling(
            sample_batch_fn,
            tokenizer,
            args,
            output_kind=output_kind,
            flush_every=flush_every,
            reporter=reporter,
        )
    else:
        written = 0
        batch_idx = 0
        with _open_raw_output_writer(args.output, append=args.append, output_kind=output_kind) as (
            out_f,
            is_binary,
        ):
            for batch in tm.iter_sampled_passwords(
                logits_fn,
                tokenizer,
                num_samples=args.num_samples,
                batch_size=args.batch_size,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                prefix=args.prefix,
                min_bytes=args.min_bytes,
                strict_utf8=not args.allow_invalid_utf8,
                seed=args.seed,
                progress_cb=lambda done, _total: reporter.maybe_report(done),
                step_logits_fn=step_logits_fn,
                adaptive_batch=True,
            ):
                _write_raw_lines(
                    out_f, is_binary, [pw.encode("utf-8") for pw in batch]
                )
                written += len(batch)
                batch_idx += 1
                if batch_idx % flush_every == 0:
                    out_f.flush()
            out_f.flush()
    console.ok(f"Wrote {written:,} sampled passwords to {args.output}", component="sample")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    console.configure_from_args(args, stream=_resolve_log_stream(args))
    try:
        run(args)
    except BrokenPipeError:
        # Downstream consumer (e.g., `head`) closed stdout/stderr cleanly.
        try:
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            try:
                if args.output_kind == "stdout":
                    os.dup2(devnull_fd, sys.stdout.fileno())
                elif args.output_kind == "stderr":
                    os.dup2(devnull_fd, sys.stderr.fileno())
            finally:
                os.close(devnull_fd)
        except (OSError, ValueError, AttributeError):
            pass
        return 0
    finally:
        console.close_logger()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
