"""Train a Keras 3 / TensorFlow 2.22+ byte-level decoder-only Transformer.

Supports single-GPU, multi-GPU (``MirroredStrategy`` NCCL AllReduce), multi-node
LAN (``MultiWorkerMirroredStrategy`` via ``TF_CONFIG``), CPU fallback, mixed
precision (``bf16``/``fp16``/``fp32``), Flash Attention, XLA JIT compilation,
gradient accumulation, 2-stage PassGAN distillation transfer learning, and clean
``--resume`` continuation from ``.keras`` checkpoints and ``run_params.txt``.

Does not modify or import legacy ``models.py`` (``tf.compat.v1``).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import console
import transformer_model as tm

RUN_PARAMS_NAME = "run_params.txt"
STATE_NAME = "training_state.json"
CONFIG_NAME = "transformer_config.json"

_RUN_PARAM_TYPES: Dict[str, type] = {
    "training_data": str,
    "output_dir": str,
    "pretrain_samples": str,
    "preset": str,
    "max_password_bytes": int,
    "n_layers": int,
    "d_model": int,
    "n_heads": int,
    "ff_dim": int,
    "dropout": float,
    "activation": str,
    "batch_size": int,
    "grad_accum_steps": int,
    "steps": int,
    "save_every": int,
    "learning_rate": float,
    "weight_decay": float,
    "warmup_steps": int,
    "min_lr_ratio": float,
    "clipnorm": float,
    "shuffle_buffer": int,
    "truncate": bool,
    "encoding": str,
    "seed": int,
    "strategy": str,
    "precision": str,
    "cpu_threads": int,
    "inter_op_threads": int,
    "no_flash_attention": bool,
    "no_xla": bool,
}


def _atomic_write_text(text: str, path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _format_param_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def _parse_param_value(key: str, raw: str) -> Any:
    target = _RUN_PARAM_TYPES.get(key, str)
    stripped = raw.strip()
    if stripped == "":
        return None
    if target is bool:
        lower = stripped.lower()
        if lower in ("true", "1", "yes", "on"):
            return True
        if lower in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean {raw!r} for {key!r}.")
    return target(stripped)


def save_run_params(output_dir: str, args: argparse.Namespace) -> str:
    path = os.path.join(output_dir, RUN_PARAMS_NAME)
    lines = [
        "# PassGAN Keras 3 Decoder-Only Transformer run parameters (loaded on --resume)",
        f"# Saved: {datetime.datetime.now(datetime.timezone.utc).isoformat()}",
    ]
    for key in _RUN_PARAM_TYPES:
        lines.append(f"{key}={_format_param_value(getattr(args, key, None))}")
    _atomic_write_text("\n".join(lines) + "\n", path)
    console.info(f"Saved run parameters to {path}", component="train")
    return path


def load_run_params(output_dir: str) -> Dict[str, Any]:
    path = os.path.join(output_dir, RUN_PARAMS_NAME)
    if not os.path.isfile(path):
        return {}
    params: Dict[str, Any] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise ValueError(
                    f"Malformed line {line_no} in {path!r}: expected key=value."
                )
            key, val = line.split("=", 1)
            key = key.strip()
            if key in _RUN_PARAM_TYPES:
                params[key] = _parse_param_value(key, val)
    return params


def save_training_state(output_dir: str, state: Dict[str, Any]) -> str:
    path = os.path.join(output_dir, STATE_NAME)
    _atomic_write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", path)
    return path


def load_training_state(output_dir: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(output_dir, STATE_NAME)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path!r}.")
    return data


def _detect_explicit_dests(
    parser: argparse.ArgumentParser, argv: Optional[Sequence[str]]
) -> set[str]:
    if argv is None:
        import sys

        tokens = list(sys.argv[1:])
    else:
        tokens = list(argv)
    opt_to_dest: Dict[str, str] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            opt_to_dest[opt] = action.dest
    found: set[str] = set()
    for tok in tokens:
        flag = tok.split("=", 1)[0]
        if flag in opt_to_dest:
            found.add(opt_to_dest[flag])
    return found


def resolve_resume_checkpoint(
    output_dir: str, explicit_path: Optional[str] = None
) -> tuple[str, int, Optional[Dict[str, Any]]]:
    if explicit_path:
        if not os.path.isfile(explicit_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {explicit_path}")
        state = load_training_state(output_dir)
        step = int(state.get("step", 0)) if isinstance(state, dict) else 0
        return explicit_path, step, state

    state = load_training_state(output_dir)
    if isinstance(state, dict) and state.get("checkpoint"):
        ckpt = str(state["checkpoint"])
        if os.path.isfile(ckpt):
            return ckpt, int(state.get("step", 0)), state

    latest = os.path.join(output_dir, "checkpoints", "latest.keras")
    if os.path.isfile(latest):
        step = int(state.get("step", 0)) if isinstance(state, dict) else 0
        return latest, step, state

    raise FileNotFoundError(f"No resumable .keras checkpoint found in {output_dir!r}.")


def build_config_from_args(args: argparse.Namespace) -> tm.TransformerConfig:
    return tm.TransformerConfig.from_preset(
        args.preset,
        max_password_bytes=args.max_password_bytes,
        n_layers=args.n_layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
        activation=args.activation,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Keras 3 / TensorFlow 2.22+ byte-level decoder-only Transformer."
    )
    io_group = parser.add_argument_group("input / output")
    io_group.add_argument(
        "-i", "--training-data", required=False, default="", dest="training_data",
        help="Path to target password wordlist (one password per line).",
    )
    io_group.add_argument(
        "-o", "--output-dir", required=True, dest="output_dir",
        help="Output directory for .keras checkpoints, config JSON, and logs.",
    )
    io_group.add_argument(
        "--pretrain-samples", default=None, dest="pretrain_samples",
        help="Optional PassGAN sample.py output file mixed in for transfer distillation.",
    )
    io_group.add_argument(
        "--encoding", default="utf-8", help="Input text encoding (default: utf-8)."
    )
    io_group.add_argument(
        "--truncate", action="store_true",
        help="Truncate passwords longer than --max-password-bytes instead of skipping them.",
    )

    arch_group = parser.add_argument_group("model architecture")
    arch_group.add_argument(
        "--preset", choices=tuple(tm.MODEL_PRESETS), default="small",
        help="Architecture preset: tiny (~0.4M), small (~25.5M), medium (~85.5M), large (~202M).",
    )
    arch_group.add_argument("--max-password-bytes", type=int, default=None, dest="max_password_bytes")
    arch_group.add_argument("--n-layers", type=int, default=None, dest="n_layers")
    arch_group.add_argument("--d-model", type=int, default=None, dest="d_model")
    arch_group.add_argument("--n-heads", type=int, default=None, dest="n_heads")
    arch_group.add_argument("--ff-dim", type=int, default=None, dest="ff_dim")
    arch_group.add_argument("--dropout", type=float, default=None)
    arch_group.add_argument("--activation", choices=tm.VALID_ACTIVATIONS, default=None)

    train_group = parser.add_argument_group("training")
    train_group.add_argument("-b", "--batch-size", type=int, default=256, dest="batch_size")
    train_group.add_argument(
        "--grad-accum-steps", type=int, default=1, dest="grad_accum_steps",
        help="Accumulate gradients across N micro-batches before updating weights.",
    )
    train_group.add_argument("-n", "--steps", type=int, default=50000, help="Total optimizer steps.")
    train_group.add_argument("-s", "--save-every", type=int, default=2000, dest="save_every")
    train_group.add_argument("--learning-rate", type=float, default=3e-4, dest="learning_rate")
    train_group.add_argument("--weight-decay", type=float, default=0.01, dest="weight_decay")
    train_group.add_argument("--warmup-steps", type=int, default=500, dest="warmup_steps")
    train_group.add_argument("--min-lr-ratio", type=float, default=0.1, dest="min_lr_ratio")
    train_group.add_argument("--clipnorm", type=float, default=1.0)
    train_group.add_argument(
        "--shuffle-buffer", type=int, default=131072, dest="shuffle_buffer",
        help="Bounded streaming reservoir shuffle buffer size in lines (default: 131072).",
    )
    train_group.add_argument("--seed", type=int, default=None)

    dist_group = parser.add_argument_group("distributed / runtime")
    dist_group.add_argument(
        "--strategy", choices=tm.VALID_STRATEGIES, default="auto",
        help="auto (MirroredStrategy on >1 GPU), gpu, cpu, mirrored, or multi-worker.",
    )
    dist_group.add_argument(
        "--precision", choices=tm.VALID_PRECISIONS, default="auto",
        help="auto (bf16 on Ampere+/fp16 older GPU/fp32 CPU), bf16, fp16, or fp32.",
    )
    dist_group.add_argument(
        "--cpu-threads", type=int, default=None, dest="cpu_threads",
        help="CPU threads for parallel tf.data ingestion/tokenization and TF intra-op pool (default: auto).",
    )
    dist_group.add_argument(
        "--inter-op-threads", type=int, default=None, dest="inter_op_threads",
        help="TensorFlow inter-op parallelism thread pool size (default: auto).",
    )
    dist_group.add_argument(
        "--no-flash-attention", action="store_true", dest="no_flash_attention",
        help="Disable global Keras Flash Attention optimization.",
    )
    dist_group.add_argument(
        "--no-xla", action="store_true", dest="no_xla",
        help="Disable XLA JIT compilation.",
    )

    resume_group = parser.add_argument_group("resume / transfer learning")
    resume_group.add_argument(
        "--init-from", default=None, dest="init_from",
        help="Initialize weights from an existing .keras model (e.g. stage-2 fine-tuning).",
    )
    resume_group.add_argument("--resume", action="store_true")
    resume_group.add_argument("--resume-from", default=None, dest="resume_from")

    console.add_log_args(parser)

    args = parser.parse_args(argv)
    explicit_dests = _detect_explicit_dests(parser, argv)

    if args.resume and args.resume_from:
        parser.error("Use either --resume or --resume-from, not both.")
    if args.resume and args.init_from:
        parser.error("Use either --resume or --init-from, not both.")

    is_resuming = bool(args.resume or args.resume_from)
    if is_resuming and os.path.isdir(args.output_dir):
        saved = load_run_params(args.output_dir)
        for key, val in saved.items():
            if key not in explicit_dests:
                setattr(args, key, val)

    if not args.training_data:
        parser.error("--training-data (-i) is required.")
    if not os.path.isfile(args.training_data):
        parser.error(f"Training data file not found: {args.training_data}")
    if args.pretrain_samples and not os.path.isfile(args.pretrain_samples):
        parser.error(f"Pretrain samples file not found: {args.pretrain_samples}")
    if args.init_from and not os.path.isfile(args.init_from):
        parser.error(f"Initial checkpoint not found: {args.init_from}")
    if is_resuming:
        try:
            resolve_resume_checkpoint(args.output_dir, args.resume_from)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    if args.grad_accum_steps <= 0:
        parser.error("--grad-accum-steps must be positive.")
    if args.steps <= 0:
        parser.error("--steps must be positive.")
    if args.save_every <= 0:
        parser.error("--save-every must be positive.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and > 0.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and >= 0.")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be >= 0.")
    if not math.isfinite(args.min_lr_ratio) or not (0.0 <= args.min_lr_ratio <= 1.0):
        parser.error("--min-lr-ratio must be in [0, 1].")
    if not math.isfinite(args.clipnorm) or args.clipnorm <= 0:
        parser.error("--clipnorm must be finite and > 0.")
    if args.shuffle_buffer < 0:
        parser.error("--shuffle-buffer must be >= 0.")
    if args.cpu_threads is not None and args.cpu_threads <= 0:
        parser.error("--cpu-threads must be positive.")
    if args.inter_op_threads is not None and args.inter_op_threads <= 0:
        parser.error("--inter-op-threads must be positive.")

    try:
        build_config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    return args


def _encode_byte_batch_tf(
    lines,
    max_bytes: int,
    batch_size: int,
    pad_id: int,
    bos_id: int,
    eos_id: int,
):
    """Vectorized C++ UTF-8 byte batch encoder matching ``ByteTokenizer.encode_batch``."""
    import tensorflow as tf

    block_size = max_bytes + 1
    clean = tf.strings.regex_replace(lines, r"\r$", "")
    raw_lens = tf.strings.length(clean, unit="BYTE")
    lengths = tf.minimum(raw_lens, max_bytes)
    decoded = tf.cast(
        tf.io.decode_raw(clean, tf.uint8, fixed_length=max_bytes), tf.int32
    )

    bos_col = tf.fill([batch_size, 1], tf.cast(bos_id, tf.int32))
    pad_col = tf.fill([batch_size, 1], tf.cast(pad_id, tf.int32))
    pos = tf.range(block_size, dtype=tf.int32)[None, :]
    lens_2d = lengths[:, None]

    valid_mask = pos <= lens_2d
    byte_mask = pos < lens_2d
    eos_mask = tf.equal(pos, lens_2d)

    raw_x = tf.concat([bos_col, decoded], axis=1)
    x = tf.where(valid_mask, raw_x, pad_id)
    raw_y = tf.concat([decoded, pad_col], axis=1)
    y = tf.where(byte_mask, raw_y, tf.where(eos_mask, eos_id, pad_id))
    weights = tf.cast(valid_mask, tf.float32)

    x.set_shape((batch_size, block_size))
    y.set_shape((batch_size, block_size))
    weights.set_shape((batch_size, block_size))
    return x, y, weights


def _make_tf_dataset(
    paths: List[str],
    tokenizer: tm.ByteTokenizer,
    batch_size: int,
    shuffle_buffer: int,
    seed: Optional[int],
    truncate: bool,
    encoding: str,
    cpu_threads: Optional[int] = None,
):
    """Build a multi-threaded C++ ``tf.data`` pipeline (no Python GIL bottleneck)."""
    import tensorflow as tf

    seq = tokenizer.block_size
    enc_norm = encoding.lower().replace("-", "")
    if enc_norm in ("utf8", "ascii"):
        num_calls = int(cpu_threads) if cpu_threads is not None else tf.data.AUTOTUNE
        num_reads = (
            min(len(paths), int(cpu_threads))
            if cpu_threads is not None
            else tf.data.AUTOTUNE
        )
        max_bytes = tokenizer.max_password_bytes

        ds = tf.data.TextLineDataset(paths, num_parallel_reads=num_reads)
        ds = ds.map(
            lambda s: tf.strings.regex_replace(s, r"\r$", ""),
            num_parallel_calls=num_calls,
        )
        if truncate:
            ds = ds.filter(lambda s: tf.strings.length(s, unit="BYTE") > 0)
        else:
            ds = ds.filter(
                lambda s: tf.logical_and(
                    tf.strings.length(s, unit="BYTE") > 0,
                    tf.strings.length(s, unit="BYTE") <= max_bytes,
                )
            )
        if shuffle_buffer > 1:
            ds = ds.shuffle(
                buffer_size=shuffle_buffer,
                seed=seed,
                reshuffle_each_iteration=True,
            )
        ds = ds.repeat()
        ds = ds.batch(batch_size, drop_remainder=True)
        ds = ds.map(
            lambda batch_lines: _encode_byte_batch_tf(
                batch_lines,
                max_bytes=max_bytes,
                batch_size=batch_size,
                pad_id=tokenizer.pad_id,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
            ),
            num_parallel_calls=num_calls,
        )
        options = tf.data.Options()
        options.threading.private_threadpool_size = (
            int(cpu_threads) if cpu_threads is not None else 0
        )
        options.threading.max_intra_op_parallelism = 1
        options.deterministic = seed is not None
        return ds.with_options(options).prefetch(tf.data.AUTOTUNE)

    # Fallback for non-UTF-8/ASCII encodings (e.g. utf-16).
    console.warn(
        f"Using single-threaded Python fallback for encoding={encoding!r}; "
        "convert input to UTF-8 for multi-threaded C++ tf.data ingestion.",
        component="data",
    )
    sig = (
        tf.TensorSpec(shape=(batch_size, seq), dtype=tf.int32),
        tf.TensorSpec(shape=(batch_size, seq), dtype=tf.int32),
        tf.TensorSpec(shape=(batch_size, seq), dtype=tf.float32),
    )

    def _gen():
        yield from tm.iter_password_batches(
            paths=paths,
            tokenizer=tokenizer,
            batch_size=batch_size,
            shuffle_buffer=shuffle_buffer,
            seed=seed,
            truncate=truncate,
            drop_remainder=True,
            encoding=encoding,
            repeat=True,
        )

    ds = tf.data.Dataset.from_generator(_gen, output_signature=sig)
    return ds.prefetch(tf.data.AUTOTUNE)


def train(args: argparse.Namespace) -> None:
    is_resuming = bool(args.resume or args.resume_from)
    resume_ckpt: Optional[str] = None
    start_step = 0
    if is_resuming:
        resume_ckpt, start_step, _prev = resolve_resume_checkpoint(
            args.output_dir, args.resume_from
        )

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    config_path = os.path.join(args.output_dir, CONFIG_NAME)
    if is_resuming and os.path.isfile(config_path):
        config = tm.TransformerConfig.load_json(config_path)
    else:
        config = build_config_from_args(args)
    config.save_json(config_path)
    save_run_params(args.output_dir, args)

    est_params = tm.estimate_param_count(config)
    console.get_logger().banner(
        "PassGAN Keras 3 Byte-Transformer Training" + (" (RESUMED)" if is_resuming else ""),
        f"preset={args.preset} | params~={est_params:,} | max_bytes={config.max_password_bytes} | "
        f"batch={args.batch_size} | accum={args.grad_accum_steps} | "
        f"step={start_step:,}/{args.steps:,} | strategy={args.strategy} | precision={args.precision}",
    )

    if start_step >= args.steps:
        console.ok(
            f"Checkpoint is already at step {start_step:,} (>= --steps {args.steps:,}); nothing to do.",
            component="train",
        )
        return

    console.task("Importing Keras 3 / TensorFlow 2.22+ and configuring runtime...", component="train")
    import keras
    import tensorflow as tf

    if args.seed is not None:
        keras.utils.set_random_seed(args.seed)

    runtime_info = tm.configure_runtime(
        precision=args.precision,
        flash_attention=not args.no_flash_attention,
        xla_jit=not args.no_xla,
        cpu_threads=args.cpu_threads,
        inter_op_threads=args.inter_op_threads,
    )
    eff_threads = args.cpu_threads if args.cpu_threads is not None else (os.cpu_count() or 1)
    console.info(
        f"Parallel tf.data C++ input pipeline enabled (cpu_threads={eff_threads}, "
        f"inter_op_threads={args.inter_op_threads or 'auto'}).",
        component="compute",
    )
    strategy = tm.build_strategy(args.strategy)
    num_replicas = int(getattr(strategy, "num_replicas_in_sync", 1))
    global_batch = args.batch_size * max(1, num_replicas)
    console.info(
        f"Distribution strategy: {type(strategy).__name__} | replicas={num_replicas} | "
        f"global_batch={global_batch} | effective_batch={global_batch * args.grad_accum_steps}",
        component="compute",
    )

    input_paths: List[str] = []
    if args.pretrain_samples:
        input_paths.append(args.pretrain_samples)
        console.info(
            f"Transfer distillation enabled: mixing PassGAN samples from {args.pretrain_samples}",
            component="data",
        )
    input_paths.append(args.training_data)

    tokenizer = tm.ByteTokenizer(
        max_password_bytes=config.max_password_bytes,
        pad_id=config.pad_id,
        bos_id=config.bos_id,
        eos_id=config.eos_id,
    )
    dataset = _make_tf_dataset(
        paths=input_paths,
        tokenizer=tokenizer,
        batch_size=global_batch,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
        truncate=args.truncate,
        encoding=args.encoding,
        cpu_threads=args.cpu_threads,
    )

    with strategy.scope():
        if resume_ckpt:
            console.task(f"Restoring model from {resume_ckpt} (step {start_step:,})...", component="ckpt")
            model = tm.load_transformer_model(resume_ckpt)
        elif args.init_from:
            console.task(f"Initializing weights for transfer learning from {args.init_from}...", component="ckpt")
            model = tm.load_transformer_model(args.init_from)
        else:
            model = tm.build_decoder_transformer(config)

        tm.compile_transformer(
            model,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            total_steps=args.steps,
            min_lr_ratio=args.min_lr_ratio,
            grad_accum_steps=args.grad_accum_steps,
            clipnorm=args.clipnorm,
            jit_compile=not args.no_xla,
        )

    latest_ckpt = os.path.join(ckpt_dir, "latest.keras")
    remaining_steps = args.steps - start_step
    reporter = console.ProgressReporter(
        label="Training",
        total=args.steps,
        unit="step",
        interval_seconds=1.0,
        component="train",
    )

    def _save_ckpt(step: int, loss_val: Optional[float] = None) -> None:
        step_path = os.path.join(ckpt_dir, f"model_{step}.keras")
        model.save(step_path)
        model.save(latest_ckpt)
        save_training_state(
            args.output_dir,
            {
                "step": int(step),
                "checkpoint": step_path,
                "latest_checkpoint": latest_ckpt,
                "loss": None if loss_val is None else float(loss_val),
                "preset": args.preset,
                "max_password_bytes": config.max_password_bytes,
                "vocab_size": config.vocab_size,
                "runtime": runtime_info,
                "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            },
        )
        console.ok(f"Saved checkpoint {step_path} and updated latest.keras", component="ckpt")

    class _StatusAndCheckpointCallback(keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.current_step = start_step
            self.last_loss: Optional[float] = None
            self.last_saved = start_step
            self._t0 = time.monotonic()

        def on_train_batch_end(self, batch: int, logs: Optional[Dict[str, Any]] = None) -> None:
            self.current_step = start_step + batch + 1
            loss_val = float(logs["loss"]) if logs and "loss" in logs else None
            self.last_loss = loss_val
            extra = ""
            if loss_val is not None and math.isfinite(loss_val):
                bpb = loss_val / math.log(2.0)
                extra = f"loss={loss_val:.4f} | bpb={bpb:.3f}"
            elif loss_val is not None:
                console.warn(f"Non-finite loss ({loss_val}) at step {self.current_step}", component="train")
            reporter.maybe_report(self.current_step, extra=extra, force=(batch == 0))

            if self.current_step % args.save_every == 0 and self.current_step < args.steps:
                _save_ckpt(self.current_step, loss_val)
                self.last_saved = self.current_step

        def on_train_end(self, logs: Optional[Dict[str, Any]] = None) -> None:
            del logs
            if self.current_step != self.last_saved:
                _save_ckpt(self.current_step, self.last_loss)
                self.last_saved = self.current_step

    cb = _StatusAndCheckpointCallback()
    try:
        model.fit(
            dataset,
            epochs=1,
            steps_per_epoch=remaining_steps,
            verbose=0,
            callbacks=[cb],
        )
        console.ok(
            f"Training finished at step {cb.current_step:,} in "
            f"{console.format_duration(time.monotonic() - cb._t0)}.",
            component="train",
        )
    except KeyboardInterrupt:
        console.warn(
            f"Interrupted at step {cb.current_step:,}; saving emergency checkpoint...",
            component="train",
        )
        _save_ckpt(cb.current_step, cb.last_loss)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    console.configure_from_args(args)
    console.info("Starting PassGAN Keras 3 Transformer trainer...", component="train")
    try:
        train(args)
    finally:
        console.close_logger()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
