"""Train a PassGAN WGAN-GP model on a password wordlist.

Supports single-device, multi-GPU, multi-CPU, combined CPU+GPU (``all``),
and synchronous parameter-server LAN training without modifying the PassGAN
model architecture or checkpoint variable names.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import re
import threading
import time
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

import numpy as np

import compute
import console
import distributed
import tflib as lib
import tflib.plot
import utils

TRAINING_STATE_NAME = "training_state.json"
RUN_PARAMS_NAME = "run_params.txt"
_CKPT_STEP_RE = re.compile(r"(?:checkpoint_)?(\d+)\.ckpt$")

# Keys persisted in human-readable run_params.txt (type converters used when loading).
_RUN_PARAM_TYPES: Dict[str, type] = {
    "training_data": str,
    "output_dir": str,
    "save_every": int,
    "iters": int,
    "batch_size": int,
    "seq_length": int,
    "layer_dim": int,
    "critic_iters": int,
    "lamb": float,
    "learning_rate": float,
    "max_vocab_size": int,
    "encoding": str,
    "seed": int,
    "storage": str,
    "cache_dir": str,
    "max_dataset_ram_mb": float,
    "chunk_size": int,
    "jsd_sample_size": int,
    "device": str,
    "num_gpus": int,
    "num_cpus": int,
    "cpu_threads": int,
    "inter_op_threads": int,
    "gpu_weight": float,
    "cpu_weight": float,
    "no_gpu_memory_growth": bool,
    "gpu_memory_fraction": float,
    "auto_batch_size": bool,
    "lan_compress": bool,
    "fast_gpu_conv": bool,
    "no_fast_conv": bool,
    "xla": bool,
    "no_tf32": bool,
    "no_grad_packing": bool,
    "eval_every": int,
    "plot_every": int,
    "no_plots": bool,
    "no_prefetch": bool,
    "no_resident_gpu": bool,
}


def _format_param_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _parse_param_value(key: str, raw: str) -> Any:
    target_type = _RUN_PARAM_TYPES.get(key, str)
    stripped = raw.strip()
    if stripped == "":
        return None
    if target_type is bool:
        lower = stripped.lower()
        if lower in ("true", "1", "yes", "on"):
            return True
        if lower in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean value {raw!r} for {key!r}.")
    return target_type(stripped)


def save_run_params(output_dir: str, args: argparse.Namespace) -> str:
    """Save effective training execution parameters to plain-text ``run_params.txt``."""
    os.makedirs(output_dir, exist_ok=True)
    target = os.path.join(output_dir, RUN_PARAMS_NAME)
    lines = [
        "# PassGAN training parameters (auto-loaded on --resume; explicit CLI flags override)",
        f"# Saved: {datetime.datetime.now(datetime.timezone.utc).isoformat()}",
    ]
    for key in _RUN_PARAM_TYPES:
        val = getattr(args, key, None)
        lines.append(f"{key}={_format_param_value(val)}")
    utils._atomic_write_text("\n".join(lines) + "\n", target)
    console.info(f"Saved execution parameters to {target}", component="train")
    return target


def load_run_params(output_dir: str) -> Dict[str, Any]:
    """Load plain-text ``run_params.txt`` from ``output_dir`` into typed Python values."""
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
                raise ValueError(f"Malformed line {line_no} in {path}: {raw_line.rstrip()!r}")
            key, val = line.split("=", 1)
            key = key.strip()
            if key not in _RUN_PARAM_TYPES:
                continue
            params[key] = _parse_param_value(key, val)
    return params


def _detect_explicit_dests(
    parser: argparse.ArgumentParser, argv: Optional[Sequence[str]]
) -> set[str]:
    """Determine which argparse destinations were explicitly supplied on the CLI."""
    import sys

    tokens = list(sys.argv[1:] if argv is None else argv)
    opt_to_dest: Dict[str, str] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            opt_to_dest[opt] = action.dest
    explicit: set[str] = set()
    for tok in tokens:
        if tok == "--":
            break
        if tok.startswith("-"):
            flag = tok.split("=", 1)[0]
            if flag in opt_to_dest:
                explicit.add(opt_to_dest[flag])
    return explicit


def _apply_saved_params(
    args: argparse.Namespace, saved: Dict[str, Any], explicit_dests: set[str]
) -> list[str]:
    """Fill non-overridden CLI arguments from saved ``run_params.txt`` values."""
    restored_keys: list[str] = []
    # Never overwrite the target output_dir or resume flags from file.
    skip = {"output_dir"}
    for key, val in saved.items():
        if key in skip or key in explicit_dests:
            continue
        if hasattr(args, key):
            setattr(args, key, val)
            restored_keys.append(key)
    return restored_keys


def parse_checkpoint_step(checkpoint_path: str) -> Optional[int]:
    """Extract numeric iteration step from a checkpoint prefix like ``checkpoint_5000.ckpt``."""
    base = os.path.basename(checkpoint_path)
    match = _CKPT_STEP_RE.search(base)
    return int(match.group(1)) if match else None


def save_training_state(output_dir: str, state: Dict[str, Any]) -> str:
    """Persist training resume metadata atomically inside ``output_dir``."""
    target = os.path.join(output_dir, TRAINING_STATE_NAME)
    payload = dict(state)
    payload["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    utils._atomic_write_text(json.dumps(payload, indent=2), target)
    return target


def load_training_state(output_dir: str) -> Optional[Dict[str, Any]]:
    """Load ``training_state.json`` from ``output_dir``, or return None if absent."""
    path = os.path.join(output_dir, TRAINING_STATE_NAME)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupted training state file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid training state schema in {path}: expected JSON object.")
    return data


def _read_tf_latest_checkpoint(checkpoints_dir: str) -> Optional[str]:
    """Parse TensorFlow's ``checkpoint`` text index without importing TensorFlow."""
    index_file = os.path.join(checkpoints_dir, "checkpoint")
    if not os.path.isfile(index_file):
        return None
    try:
        with open(index_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line.startswith("model_checkpoint_path:"):
                    raw_val = line.split(":", 1)[1].strip().strip('"')
                    if not raw_val:
                        continue
                    return (
                        raw_val
                        if os.path.isabs(raw_val)
                        else os.path.join(checkpoints_dir, raw_val)
                    )
    except OSError:
        return None
    return None


def _verify_checkpoint_files(ckpt_prefix: str) -> None:
    if ckpt_prefix.endswith(".meta"):
        raise ValueError(
            f'Pass checkpoint prefix without ".meta" (e.g., "{ckpt_prefix[:-5]}").'
        )
    if not os.path.isfile(ckpt_prefix + ".meta"):
        raise FileNotFoundError(f'Checkpoint meta file not found: "{ckpt_prefix}.meta"')
    if not os.path.isfile(ckpt_prefix + ".index"):
        raise FileNotFoundError(f'Checkpoint index file not found: "{ckpt_prefix}.index"')


def resolve_resume_checkpoint(
    output_dir: str, resume_from: Optional[str] = None
) -> Tuple[str, int, Optional[Dict[str, Any]]]:
    """Locate the checkpoint prefix, iteration step, and saved state for resuming."""
    state = load_training_state(output_dir)

    if resume_from:
        ckpt_prefix = resume_from
        _verify_checkpoint_files(ckpt_prefix)
        step = parse_checkpoint_step(ckpt_prefix)
        if step is None:
            if state is not None and isinstance(state.get("step"), int):
                step = int(state["step"])
            else:
                step = 0
        return ckpt_prefix, max(0, int(step)), state

    # Prefer training_state.json when its checkpoint still exists on disk.
    if state is not None and isinstance(state.get("checkpoint"), str):
        candidate = state["checkpoint"]
        if os.path.isfile(candidate + ".meta") and os.path.isfile(candidate + ".index"):
            step = int(state.get("step", parse_checkpoint_step(candidate) or 0))
            return candidate, max(0, step), state

    ckpt_dir = os.path.join(output_dir, "checkpoints")
    latest = _read_tf_latest_checkpoint(ckpt_dir)
    if latest is not None:
        _verify_checkpoint_files(latest)
        step = parse_checkpoint_step(latest) or 0
        return latest, max(0, int(step)), state

    raise FileNotFoundError(
        f"No resumable checkpoint found in {output_dir!r} (checked {TRAINING_STATE_NAME} "
        f"and {os.path.join(ckpt_dir, 'checkpoint')})."
    )


def validate_resume_compatibility(
    args: argparse.Namespace, vocab_size: int, state: Optional[Dict[str, Any]]
) -> None:
    """Fail fast if resume hyperparameters conflict with saved checkpoint architecture."""
    if not state:
        return
    checks = (
        ("seq_length", args.seq_length),
        ("layer_dim", args.layer_dim),
        ("vocab_size", vocab_size),
    )
    for key, current in checks:
        if key in state and state[key] is not None and int(state[key]) != int(current):
            raise ValueError(
                f"Cannot resume: {key}={current} conflicts with saved state {key}={state[key]}."
            )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse and validate CLI arguments for PassGAN training."""
    parser = argparse.ArgumentParser(
        description="Train a PassGAN Wasserstein GAN with gradient penalty."
    )

    parser.add_argument(
        "--training-data",
        "-i",
        default="data/train.txt",
        dest="training_data",
        help="Path to training data file (one password per line) (default: data/train.txt).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        required=True,
        dest="output_dir",
        help="Output directory. Created automatically if it does not exist.",
    )
    parser.add_argument(
        "--save-every",
        "-s",
        type=int,
        default=5000,
        dest="save_every",
        help="Save model checkpoints after this many iterations (default: 5000).",
    )
    parser.add_argument(
        "--iters",
        "-n",
        type=int,
        default=200000,
        dest="iters",
        help="Total number of training iterations (default: 200000).",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=64,
        dest="batch_size",
        help="Batch size (default: 64; use --auto-batch-size to tune to local hardware).",
    )
    parser.add_argument(
        "--auto-batch-size",
        action="store_true",
        dest="auto_batch_size",
        help="Detect GPU VRAM / RAM at startup and auto-select the largest safe power-of-two batch size.",
    )
    parser.add_argument(
        "--seq-length",
        "-l",
        type=int,
        default=10,
        dest="seq_length",
        help="Maximum password length (default: 10).",
    )
    parser.add_argument(
        "--layer-dim",
        "-d",
        type=int,
        default=128,
        dest="layer_dim",
        help="Hidden layer dimensionality for generator and discriminator (default: 128).",
    )
    parser.add_argument(
        "--critic-iters",
        "-c",
        type=int,
        default=10,
        dest="critic_iters",
        help="Number of discriminator updates per generator update (default: 10).",
    )
    parser.add_argument(
        "--lambda",
        "-p",
        type=float,
        default=10.0,
        dest="lamb",
        help="Gradient penalty lambda hyperparameter (default: 10.0).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        dest="learning_rate",
        help="Adam optimizer learning rate (default: 1e-4).",
    )
    parser.add_argument(
        "--max-vocab-size",
        type=int,
        default=2048,
        dest="max_vocab_size",
        help="Maximum character vocabulary size including 'unk' (default: 2048).",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8",
        help="Text encoding of the training data file (default: utf-8).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible training.",
    )

    mem_group = parser.add_argument_group("memory optimization (large dictionaries)")
    mem_group.add_argument(
        "--storage",
        choices=("auto", "memory", "disk"),
        default="auto",
        help="Dataset storage: 'memory' (compact uint8/uint16 array), 'disk' (streaming memmap), or 'auto' (default).",
    )
    mem_group.add_argument(
        "--cache-dir",
        default=None,
        dest="cache_dir",
        help="Directory for temporary disk-backed .mmap cache (default: <output-dir>/.cache).",
    )
    mem_group.add_argument(
        "--max-dataset-ram-mb",
        type=float,
        default=None,
        dest="max_dataset_ram_mb",
        help="Max RAM (MiB) for encoded dataset before 'auto' switches to disk streaming.",
    )
    mem_group.add_argument(
        "--chunk-size",
        type=int,
        default=65536,
        dest="chunk_size",
        help="Rows loaded per sequential chunk in disk streaming mode (default: 65536).",
    )
    mem_group.add_argument(
        "--jsd-sample-size",
        type=int,
        default=200000,
        dest="jsd_sample_size",
        help="Max reservoir sample size used for baseline/reference JSD metrics (default: 200000).",
    )
    mem_group.add_argument(
        "--keep-cache",
        action="store_true",
        dest="keep_cache",
        help="Keep the .mmap dataset cache on disk after training (default: enabled for resuming).",
    )
    mem_group.add_argument(
        "--delete-cache",
        action="store_true",
        dest="delete_cache",
        help="Delete the persisted dataset cache when training finishes.",
    )
    mem_group.add_argument(
        "--rebuild-cache",
        action="store_true",
        dest="rebuild_cache",
        help="Force rebuilding the disk dataset cache from --training-data even if one exists.",
    )

    resume_group = parser.add_argument_group("resume training")
    resume_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint and saved state in --output-dir.",
    )
    resume_group.add_argument(
        "--resume-from",
        default=None,
        dest="resume_from",
        help="Resume training from an explicit checkpoint prefix (without .meta).",
    )

    speed_group = parser.add_argument_group("training speed optimizations")
    speed_group.add_argument(
        "--eval-every",
        type=int,
        default=100,
        dest="eval_every",
        help="Generate evaluation samples & compute JSD every N iterations (default: 100; raise to 1000+ for faster training).",
    )
    speed_group.add_argument(
        "--plot-every",
        type=int,
        default=100,
        dest="plot_every",
        help="Flush metrics/log.pkl (and JPEG plots) every N iterations (default: 100).",
    )
    speed_group.add_argument(
        "--no-plots",
        action="store_true",
        dest="no_plots",
        help="Skip rendering Matplotlib JPEG charts during training (keeps log.pkl & console metrics).",
    )
    speed_group.add_argument(
        "--no-prefetch",
        action="store_true",
        dest="no_prefetch",
        help="Disable background thread batch prefetching.",
    )
    speed_group.add_argument(
        "--no-resident-gpu",
        action="store_true",
        dest="no_resident_gpu",
        help="Disable placing compact datasets (<=256 MiB) directly into GPU VRAM.",
    )

    compute.add_compute_args(parser)
    distributed.add_lan_coordinator_args(parser, include_training=True)
    console.add_log_args(parser)

    args = parser.parse_args(argv)
    explicit_dests = _detect_explicit_dests(parser, argv)

    if args.resume and args.resume_from:
        parser.error("Use either --resume or --resume-from, not both.")
    if args.keep_cache and args.delete_cache:
        parser.error("Use either --keep-cache or --delete-cache, not both.")

    is_resuming = bool(args.resume or args.resume_from)
    if is_resuming and os.path.isdir(args.output_dir):
        try:
            saved_params = load_run_params(args.output_dir)
        except ValueError as exc:
            parser.error(str(exc))
        # Fall back to training_state.json when resuming an older run without run_params.txt.
        if not saved_params:
            try:
                old_state = load_training_state(args.output_dir) or {}
            except ValueError as exc:
                parser.error(str(exc))
            saved_params = {k: old_state[k] for k in _RUN_PARAM_TYPES if k in old_state}
        restored = _apply_saved_params(args, saved_params, explicit_dests)
        if restored:
            args._restored_param_keys = restored  # type: ignore[attr-defined]
        else:
            args._restored_param_keys = []  # type: ignore[attr-defined]
    else:
        args._restored_param_keys = []  # type: ignore[attr-defined]

    effective_cache_dir = args.cache_dir or os.path.join(args.output_dir, ".cache")
    has_cached_dataset = (
        os.path.isfile(os.path.join(effective_cache_dir, utils.CACHE_META_NAME))
        and os.path.isfile(os.path.join(effective_cache_dir, utils.CACHE_MMAP_NAME))
        and os.path.isfile(os.path.join(args.output_dir, "charmap.pickle"))
        and os.path.isfile(os.path.join(args.output_dir, "inv_charmap.pickle"))
    )

    if os.path.isfile(args.output_dir):
        parser.error(
            f'Output path "{args.output_dir}" is an existing file, expected a directory.'
        )

    if is_resuming:
        if not os.path.isdir(args.output_dir):
            parser.error(f'Output directory "{args.output_dir}" does not exist for resuming.')
        try:
            resolve_resume_checkpoint(args.output_dir, args.resume_from)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        if (args.rebuild_cache or not has_cached_dataset) and not os.path.isfile(
            args.training_data
        ):
            parser.error(
                f'Training data file "{args.training_data}" does not exist '
                f'(and no reusable cache was found in "{effective_cache_dir}").'
            )
    elif not os.path.isfile(args.training_data):
        parser.error(f'Training data file "{args.training_data}" does not exist.')
    if args.save_every <= 0:
        parser.error("--save-every must be a positive integer.")
    if args.iters <= 0:
        parser.error("--iters must be a positive integer.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be a positive integer.")
    if args.seq_length <= 0:
        parser.error("--seq-length must be a positive integer.")
    if args.layer_dim <= 0:
        parser.error("--layer-dim must be a positive integer.")
    if args.critic_iters <= 0:
        parser.error("--critic-iters must be a positive integer.")
    if not math.isfinite(args.lamb) or args.lamb < 0:
        parser.error("--lambda must be a finite number >= 0.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be a finite number > 0.")
    if args.max_vocab_size < 2:
        parser.error("--max-vocab-size must be at least 2.")
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be a positive integer.")
    if args.jsd_sample_size < 0:
        parser.error("--jsd-sample-size must be >= 0.")
    if args.max_dataset_ram_mb is not None and (
        not math.isfinite(args.max_dataset_ram_mb) or args.max_dataset_ram_mb <= 0
    ):
        parser.error("--max-dataset-ram-mb must be a finite number > 0.")
    if args.eval_every <= 0:
        parser.error("--eval-every must be a positive integer.")
    if args.plot_every <= 0:
        parser.error("--plot-every must be a positive integer.")

    try:
        compute.compute_config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    distributed.validate_lan_args(parser, args)

    return args


def initdirs(args: argparse.Namespace) -> None:
    """Ensure output, checkpoint, and sample directories exist."""
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "samples"), exist_ok=True)


def savemaps(
    args: argparse.Namespace, charmap: Dict[str, int], inv_charmap: list[str]
) -> None:
    """Save character lookup maps atomically into ``args.output_dir``."""
    utils.save_charmaps(args.output_dir, charmap, inv_charmap)


def inf_train_gen(
    lines: Sequence[str],
    batch_size: int,
    charmap: Dict[str, int],
    rng: Optional[np.random.Generator] = None,
) -> Iterator[np.ndarray]:
    """Yield shuffled batches of integer-encoded passwords indefinitely."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive (got {batch_size}).")
    if not charmap:
        raise ValueError("charmap must be non-empty.")
    if len(lines) < batch_size:
        raise ValueError(
            f"Dataset size ({len(lines)}) is smaller than batch_size ({batch_size})."
        )

    unk_idx = charmap.get(utils.UNK_TOKEN, 0)
    data = list(lines)
    generator = rng if rng is not None else np.random.default_rng()
    idx_dtype = np.int32 if len(data) < (1 << 31) else np.int64

    while True:
        indices = generator.permutation(len(data)).astype(idx_dtype, copy=False)
        for start in range(0, len(data) - batch_size + 1, batch_size):
            batch_indices = indices[start : start + batch_size]
            yield np.array(
                [[charmap.get(c, unk_idx) for c in data[int(idx)]] for idx in batch_indices],
                dtype=np.int32,
            )


def _compute_validation_jsd(
    lines: Sequence[str], batch_size: int
) -> list[utils.NgramLanguageModel]:
    """Compute held-out n-gram JSD baselines (if dataset is large enough) and return full LMs."""
    val_size = min(10 * batch_size, len(lines) // 10)
    if val_size > 0 and len(lines) - val_size > 0:
        train_split = lines[val_size:]
        val_split = lines[:val_size]
        true_split_lms = [
            utils.NgramLanguageModel(i + 1, train_split, tokenize=False)
            for i in range(4)
        ]
        val_lms = [
            utils.NgramLanguageModel(i + 1, val_split, tokenize=False)
            for i in range(4)
        ]
        for i in range(4):
            jsd = true_split_lms[i].js_with(val_lms[i])
            console.info(f"Validation baseline JSD for n={i + 1}: {jsd:.6f}", component="eval")
    else:
        console.warn(
            "Dataset too small for a held-out validation split; skipping baseline JSD report.",
            component="eval",
        )

    return [utils.NgramLanguageModel(i + 1, lines, tokenize=False) for i in range(4)]


def _log_iteration_samples(
    args: argparse.Namespace,
    iteration: int,
    generate_samples_fn,
    true_char_ngram_lms: Sequence[utils.NgramLanguageModel],
) -> None:
    samples = []
    for _ in range(10):
        samples.extend(generate_samples_fn())

    for i in range(4):
        lm = utils.NgramLanguageModel(i + 1, samples, tokenize=False)
        lib.plot.plot(f"js{i + 1}", lm.js_with(true_char_ngram_lms[i]))

    sample_path = os.path.join(
        args.output_dir, "samples", f"samples_{iteration}.txt"
    )
    with open(sample_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write("".join(s) + "\n")


def _train_lan_coordinator(
    args: argparse.Namespace,
    dataset: utils.EncodedDataset,
    true_char_ngram_lms: Sequence[utils.NgramLanguageModel],
    cfg: compute.ComputeConfig,
    cache_dir: str,
    resume_ckpt: Optional[str] = None,
    start_step: int = 0,
    prev_state: Optional[Dict[str, Any]] = None,
) -> None:
    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    plan = compute.resolve_devices(cfg)
    console.info(f"Coordinator {plan.summary()}", component="compute")

    if args.seed is not None:
        np.random.seed(args.seed)
        tf.set_random_seed(args.seed)

    lib.delete_all_params()
    lib.delete_param_aliases()
    tf.reset_default_graph()

    charmap = dataset.charmap
    inv_charmap = dataset.inv_charmap
    vocab_size = len(charmap)
    graph = compute.build_multi_device_train_graph(
        batch_size=args.batch_size,
        seq_length=args.seq_length,
        layer_dim=args.layer_dim,
        vocab_size=vocab_size,
        lamb=args.lamb,
        learning_rate=args.learning_rate,
        plan=plan,
        fast_gpu_conv=cfg.fast_gpu_conv,
        pack_gradients=cfg.pack_gradients,
    )
    gen_params = graph["gen_params"]
    disc_params = graph["disc_params"]
    all_params = gen_params + disc_params

    # External gradient placeholders so the coordinator applies aggregated LAN grads.
    with tf.device(plan.ps_device):
        gen_grad_phs = [tf.placeholder(tf.float32, shape=v.shape) for v in gen_params]
        disc_grad_phs = [tf.placeholder(tf.float32, shape=v.shape) for v in disc_params]
        gen_apply_op = graph["gen_optimizer"].apply_gradients(
            list(zip(gen_grad_phs, gen_params))
        )
        disc_apply_op = graph["disc_optimizer"].apply_gradients(
            list(zip(disc_grad_phs, disc_params))
        )

    if resume_ckpt:
        lib.plot.load_state(args.output_dir, start_iter=start_step)
    else:
        lib.plot.reset(args.output_dir)

    model_saver = tf.train.Saver()
    sess_config = compute.build_session_config(plan, cfg)
    rng = _init_rng(args.seed, prev_state)
    gen = dataset.iter_batches(args.batch_size, rng=rng, chunk_size=args.chunk_size)
    gen_lock = threading.Lock()
    sess_lock = threading.Lock()
    last_saved_iter = start_step if resume_ckpt else -1
    include_local = not getattr(args, "no_lan_include_local", False)

    def batch_provider(critic_iters: int, _batch_size: int) -> np.ndarray:
        with gen_lock:
            return np.stack([next(gen) for _ in range(critic_iters)], axis=0)

    def run_local_grads(
        session, critic_batches: np.ndarray
    ) -> Tuple[float, list[Tuple[str, np.ndarray]]]:
        gen_grad_tensors = [g for g, _v in graph["gen_grads_and_vars"]]
        disc_grad_tensors = [g for g, _v in graph["disc_grads_and_vars"]]
        disc_accum = [np.zeros(tuple(v.shape.as_list()), dtype=np.float64) for v in disc_params]
        disc_costs = []

        with sess_lock:
            for i in range(len(critic_batches)):
                d_cost, d_grads = session.run(
                    [graph["disc_cost"], disc_grad_tensors],
                    feed_dict={graph["real_inputs_discrete"]: critic_batches[i]},
                )
                disc_costs.append(float(d_cost))
                for idx, g_val in enumerate(d_grads):
                    disc_accum[idx] += g_val
            g_grads = session.run(gen_grad_tensors)

        n = float(len(critic_batches))
        packed: list[Tuple[str, np.ndarray]] = []
        for var, g_val in zip(gen_params, g_grads):
            packed.append((f"gen:{var.name}", np.asarray(g_val, dtype=np.float32)))
        for var, d_sum in zip(disc_params, disc_accum):
            packed.append((f"disc:{var.name}", (d_sum / n).astype(np.float32)))
        return float(np.mean(disc_costs)), packed

    with tf.Session(config=sess_config) as session:
        if resume_ckpt:
            console.task(f"Restoring checkpoint {resume_ckpt} (step {start_step:,})...", component="ckpt")
            model_saver.restore(session, resume_ckpt)
            console.ok(f"Resumed LAN coordinator from step {start_step:,}.", component="ckpt")
        else:
            session.run(tf.global_variables_initializer())

        def get_weights() -> list[Tuple[str, np.ndarray]]:
            with sess_lock:
                vals = session.run(all_params)
            return [(v.name, np.asarray(val, dtype=np.float32)) for v, val in zip(all_params, vals)]

        def generate_samples():
            with sess_lock:
                raw = session.run(graph["fake_inputs"])
            token_indices = np.argmax(raw, axis=2)
            return utils.decode_samples(token_indices, inv_charmap, strip_padding=False)

        def save_checkpoint(step: int) -> None:
            nonlocal last_saved_iter
            ckpt_path = os.path.join(
                args.output_dir, "checkpoints", f"checkpoint_{step}.ckpt"
            )
            console.task(f"Saving checkpoint at step {step:,} -> {ckpt_path}", component="ckpt")
            with sess_lock:
                model_saver.save(session, ckpt_path)
            save_training_state(
                args.output_dir,
                _build_state_dict(args, step, ckpt_path, vocab_size, cache_dir, rng),
            )
            console.ok(f"Saved checkpoint_{step}.ckpt and {TRAINING_STATE_NAME}", component="ckpt")
            last_saved_iter = step

        reporter = console.ProgressReporter(
            label="LAN training",
            total=args.iters,
            unit="iter",
            interval_seconds=2.0,
            component="lan",
        )

        def apply_step(info: Dict) -> None:
            step = int(info["step"])
            grad_map = dict(info["grads"])
            feed = {}
            for ph, var in zip(gen_grad_phs, gen_params):
                feed[ph] = grad_map[f"gen:{var.name}"]
            for ph, var in zip(disc_grad_phs, disc_params):
                feed[ph] = grad_map[f"disc:{var.name}"]
            with sess_lock:
                session.run([disc_apply_op, gen_apply_op], feed_dict=feed)

            disc_cost_val = float(info["disc_cost"])
            lib.plot.plot("train disc cost", disc_cost_val)
            reporter.maybe_report(step + 1, extra=f"disc_cost={disc_cost_val:.4f}")
            if step % 100 == 0 and step > 0:
                _log_iteration_samples(args, step, generate_samples, true_char_ngram_lms)
            if step % args.save_every == 0 and step > 0:
                save_checkpoint(step)
            if step % 100 == 0:
                lib.plot.flush()
            lib.plot.tick()

        coord_config = {
            "seq_length": args.seq_length,
            "layer_dim": args.layer_dim,
            "vocab_size": vocab_size,
            "batch_size": args.batch_size,
            "critic_iters": args.critic_iters,
            "lamb": args.lamb,
            "learning_rate": args.learning_rate,
        }

        with distributed.TrainingCoordinatorServer(
            config=coord_config,
            batch_provider=batch_provider,
            get_weights=get_weights,
            apply_step=apply_step,
            total_iters=args.iters,
            min_workers=args.lan_min_workers,
            host=args.lan_host,
            port=args.lan_port,
            auth_token=args.lan_token,
            start_step=start_step,
            compress=bool(getattr(args, "lan_compress", False)),
        ) as coord:
            console.get_logger().banner(
                "PassGAN LAN Training Coordinator",
                f"Listening at {coord.url} (bind={args.lan_host}:{coord.address[1]}) | "
                f"step={start_step:,}/{args.iters:,} | min_workers={args.lan_min_workers} | local_worker={include_local}",
            )
            try:
                if include_local:
                    while not coord.is_done:
                        cur_step = coord.step
                        batches = batch_provider(args.critic_iters, args.batch_size)
                        d_cost, packed = run_local_grads(session, batches)
                        try:
                            coord.submit_grads(
                                "coordinator-local",
                                cur_step,
                                args.batch_size,
                                d_cost,
                                packed,
                            )
                        except RuntimeError:
                            # Step advanced concurrently by remote workers; move to next step.
                            continue
                else:
                    console.info("Coordinator-only mode: waiting for LAN workers...", component="lan")
                    coord.wait_until_done()

                if last_saved_iter != coord.step and coord.step > 0:
                    save_checkpoint(coord.step)
                lib.plot.flush()
                console.ok(f"LAN training finished at step {coord.step:,}.", component="train")
            except KeyboardInterrupt:
                console.warn(
                    f"LAN training interrupted at step {coord.step:,}; saving checkpoint & logs...",
                    component="lan",
                )
                if coord.step > 0 and last_saved_iter != coord.step:
                    save_checkpoint(coord.step)
                lib.plot.flush()


def _init_rng(
    seed: Optional[int], prev_state: Optional[Dict[str, Any]]
) -> np.random.Generator:
    rng = np.random.default_rng(seed)
    if prev_state and isinstance(prev_state.get("rng_state"), dict):
        try:
            rng.bit_generator.state = prev_state["rng_state"]
            console.debug("Restored NumPy RNG state from training_state.json.", component="train")
        except Exception as exc:
            console.warn(f"Could not restore RNG state ({exc}); continuing with fresh RNG.", component="train")
    return rng


def _build_state_dict(
    args: argparse.Namespace,
    step: int,
    ckpt_path: str,
    vocab_size: int,
    cache_dir: str,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    return {
        "step": int(step),
        "checkpoint": ckpt_path,
        "iters_target": int(args.iters),
        "batch_size": int(args.batch_size),
        "seq_length": int(args.seq_length),
        "layer_dim": int(args.layer_dim),
        "critic_iters": int(args.critic_iters),
        "lamb": float(args.lamb),
        "learning_rate": float(args.learning_rate),
        "vocab_size": int(vocab_size),
        "seed": args.seed,
        "rng_state": rng.bit_generator.state,
        "cache_dir": os.path.abspath(cache_dir),
        "training_data": os.path.abspath(args.training_data),
    }


def _open_or_build_dataset(
    args: argparse.Namespace,
    cache_dir: str,
    available_ram_bytes: Optional[int],
    is_resuming: bool,
) -> utils.EncodedDataset:
    keep_cache = not getattr(args, "delete_cache", False)
    rebuild = bool(getattr(args, "rebuild_cache", False))

    if is_resuming and not rebuild:
        try:
            return utils.load_dataset_cache(
                cache_dir=cache_dir,
                charmap_dir=args.output_dir,
                max_length=args.seq_length,
                keep_cache=keep_cache,
            )
        except (FileNotFoundError, ValueError) as exc:
            if not os.path.isfile(args.training_data):
                raise
            console.warn(
                f"Could not reuse disk cache ({exc}); rebuilding from {args.training_data}.",
                component="data",
            )

    return utils.prepare_training_dataset(
        path=args.training_data,
        max_length=args.seq_length,
        max_vocab_size=args.max_vocab_size,
        encoding=args.encoding,
        storage=args.storage,
        cache_dir=cache_dir,
        max_dataset_ram_mb=args.max_dataset_ram_mb,
        available_ram_bytes=available_ram_bytes,
        jsd_sample_size=args.jsd_sample_size,
        write_chunk_rows=args.chunk_size,
        seed=args.seed,
        keep_cache=keep_cache,
        persistent_cache=True,
    )


def train(args: argparse.Namespace) -> None:
    """Run (or resume) PassGAN WGAN-GP training according to ``args``."""
    cfg = compute.compute_config_from_args(args)
    is_resuming = bool(getattr(args, "resume", False) or getattr(args, "resume_from", None))
    resume_ckpt: Optional[str] = None
    start_step = 0
    prev_state: Optional[Dict[str, Any]] = None

    if is_resuming:
        resume_ckpt, start_step, prev_state = resolve_resume_checkpoint(
            args.output_dir, getattr(args, "resume_from", None)
        )
        restored_keys = getattr(args, "_restored_param_keys", [])
        if restored_keys:
            console.info(
                f"Restored {len(restored_keys)} parameter(s) from {RUN_PARAMS_NAME}: "
                + ", ".join(restored_keys),
                component="train",
            )

    console.get_logger().banner(
        "PassGAN WGAN-GP Training (RESUMED)" if is_resuming else "PassGAN WGAN-GP Training",
        f"data={args.training_data} | out={args.output_dir} | "
        f"step={start_step:,}/{args.iters:,} | batch={args.batch_size} | "
        f"seq={args.seq_length} | device={args.device} | storage={args.storage}",
    )
    console.task(f"Preparing output directories under {args.output_dir}...", component="train")
    initdirs(args)

    hw = compute.detect_hardware()
    cache_dir = args.cache_dir or (
        prev_state.get("cache_dir") if isinstance(prev_state, dict) and prev_state.get("cache_dir")
        else os.path.join(args.output_dir, ".cache")
    )
    args.cache_dir = cache_dir

    with _open_or_build_dataset(
        args=args,
        cache_dir=cache_dir,
        available_ram_bytes=hw.available_ram_bytes,
        is_resuming=is_resuming,
    ) as dataset:
        charmap = dataset.charmap
        inv_charmap = dataset.inv_charmap
        if is_resuming:
            validate_resume_compatibility(args, len(charmap), prev_state)

        # Auto-select maximum safe batch size only when explicitly requested (default stays 64).
        if getattr(args, "auto_batch_size", False):
            plan_preview = compute.resolve_devices(cfg, hardware=hw)
            args.batch_size = compute.auto_select_batch_size(
                plan=plan_preview,
                hardware=hw,
                seq_length=args.seq_length,
                layer_dim=args.layer_dim,
                vocab_size=len(charmap),
                training=True,
                gpu_memory_fraction=cfg.gpu_memory_fraction,
                max_dataset_rows=dataset.num_lines,
            )

        if dataset.num_lines < args.batch_size:
            raise ValueError(
                f"Loaded {dataset.num_lines} usable passwords, fewer than --batch-size ({args.batch_size})."
            )

        save_run_params(args.output_dir, args)
        savemaps(args, charmap, inv_charmap)

        if dataset.sample_lines:
            console.task(
                f"Computing held-out n-gram JSD baselines on {len(dataset.sample_lines):,} sampled lines...",
                component="eval",
            )
            true_char_ngram_lms = _compute_validation_jsd(
                dataset.sample_lines, args.batch_size
            )
            # Free raw sample strings before TensorFlow allocates memory.
            dataset.sample_lines.clear()
            gc.collect()
        else:
            console.info(
                "Skipping baseline JSD evaluation (--jsd-sample-size 0 or no cached sample).",
                component="eval",
            )
            true_char_ngram_lms = [
                utils.NgramLanguageModel(i + 1, [], tokenize=False) for i in range(4)
            ]

        compute.check_memory_budget(
            args.batch_size, args.seq_length, args.layer_dim, len(charmap), training=True
        )

        if is_resuming and start_step >= args.iters:
            console.ok(
                f"Checkpoint is already at step {start_step:,} (>= --iters {args.iters:,}); nothing to do.",
                component="train",
            )
            return

        if getattr(args, "lan_coordinator", False):
            _train_lan_coordinator(
                args,
                dataset,
                true_char_ngram_lms,
                cfg,
                cache_dir=cache_dir,
                resume_ckpt=resume_ckpt,
                start_step=start_step,
                prev_state=prev_state,
            )
            return

        # Lazy TF import keeps CLI parsing fast; announce because first import can pause briefly.
        console.task(
            "Importing TensorFlow and resolving compute devices (may take a few seconds)...",
            component="train",
        )
        import tensorflow.compat.v1 as tf

        tf.disable_v2_behavior()

        plan = compute.resolve_devices(cfg)
        console.info(plan.summary(), component="compute")
        if plan.num_gpus > 0:
            compute.configure_tf32(cfg.tf32)

        if args.seed is not None:
            console.info(f"Using deterministic seed: {args.seed}", component="train")
            np.random.seed(args.seed)
            tf.set_random_seed(args.seed)

        lib.delete_all_params()
        lib.delete_param_aliases()
        tf.reset_default_graph()

        # Place compact datasets (e.g., 100k passwords = 1 MiB) directly on each GPU tower
        # so training executes with ZERO feed_dict and ZERO cross-GPU PCIe batch copies.
        max_resident_bytes = 256 * 1024 * 1024
        use_resident_gpu = (
            plan.num_gpus > 0
            and not bool(getattr(args, "no_resident_gpu", False))
            and dataset.storage == "memory"
            and dataset.data.nbytes <= max_resident_bytes
        )
        gpu_dataset_vars = []
        real_inputs_tensor = None
        tower_real_inputs_tensors = None
        if use_resident_gpu:
            active_alloc = [
                (dev, count)
                for dev, count in zip(
                    plan.devices, compute.split_batch_weighted(args.batch_size, plan.weights)
                )
                if count > 0
            ]
            if all(dev.kind == "GPU" for dev, _count in active_alloc):
                tower_real_inputs_tensors = []
                for idx, (dev, sub_batch) in enumerate(active_alloc):
                    with tf.device(dev.name):
                        var_name = (
                            "passgan_gpu_dataset_cache"
                            if idx == 0
                            else f"passgan_gpu_dataset_cache_t{idx}"
                        )
                        ds_var = tf.Variable(
                            dataset.data,
                            trainable=False,
                            name=var_name,
                        )
                        gpu_dataset_vars.append(ds_var)
                        rand_idx = tf.random.uniform(
                            shape=[sub_batch],
                            minval=0,
                            maxval=dataset.num_lines,
                            dtype=tf.int32,
                        )
                        tower_real_inputs_tensors.append(
                            tf.cast(tf.gather(ds_var, rand_idx), tf.int32)
                        )
                console.ok(
                    f"GPU-resident dataset enabled ({dataset.data.nbytes / (1024 ** 2):.2f} MiB "
                    f"replicated on {len(gpu_dataset_vars)} GPU tower(s); zero PCIe batch copies).",
                    component="speed",
                )
            else:
                with tf.device("/GPU:0"):
                    ds_var = tf.Variable(
                        dataset.data,
                        trainable=False,
                        name="passgan_gpu_dataset_cache",
                    )
                    gpu_dataset_vars.append(ds_var)
                    rand_idx = tf.random.uniform(
                        shape=[args.batch_size],
                        minval=0,
                        maxval=dataset.num_lines,
                        dtype=tf.int32,
                    )
                    real_inputs_tensor = tf.cast(tf.gather(ds_var, rand_idx), tf.int32)
                console.ok(
                    f"GPU-resident dataset enabled ({dataset.data.nbytes / (1024 ** 2):.2f} MiB on /GPU:0; "
                    "zero PCIe copies per step).",
                    component="speed",
                )
        elif plan.num_gpus == 0:
            console.warn(
                "Training on CPU ONLY (no GPU active). For 200,000 iterations this can take 10+ hours; "
                "use an NVIDIA GPU (--device gpu) for ~20x-100x faster training.",
                component="speed",
            )

        graph = compute.build_multi_device_train_graph(
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            layer_dim=args.layer_dim,
            vocab_size=len(charmap),
            lamb=args.lamb,
            learning_rate=args.learning_rate,
            plan=plan,
            fast_gpu_conv=cfg.fast_gpu_conv,
            real_inputs_tensor=real_inputs_tensor,
            tower_real_inputs_tensors=tower_real_inputs_tensors,
            pack_gradients=cfg.pack_gradients,
        )
        console.info(f"Tower batch split: {graph['tower_sizes']}", component="compute")
        if plan.num_gpus > 1:
            if cfg.pack_gradients:
                console.info(
                    "Multi-GPU fused gradient packing enabled (1 contiguous transfer/tower).",
                    component="speed",
                )
            min_tower = min(graph["tower_sizes"])
            if min_tower < 256:
                console.warn(
                    f"Small per-GPU batch ({min_tower}/tower) on {plan.num_gpus} GPUs: "
                    "PassGAN is latency/PCIe-bound, so --device gpu or a larger --batch-size "
                    f"(e.g. {256 * plan.num_gpus}-{512 * plan.num_gpus}) is typically faster.",
                    component="speed",
                )
        if plan.num_gpus > 0 and cfg.fast_gpu_conv:
            console.info("GPU Conv1D native NCW layout enabled (zero transpose overhead).", component="speed")
        if plan.num_gpus > 0 and args.eval_every <= 100 and args.iters >= 10000:
            console.info(
                "Speed tip: raise --eval-every 1000 --plot-every 1000 (and try --xla --no-plots) "
                "to avoid spending hours on periodic JSD/JPEG overhead.",
                component="speed",
            )

        if resume_ckpt:
            lib.plot.load_state(args.output_dir, start_iter=start_step)
        else:
            lib.plot.reset(args.output_dir)

        # Exclude non-trainable GPU dataset caches from checkpoints to keep them 100% compatible.
        cache_var_ids = {id(v) for v in gpu_dataset_vars}
        saver_vars = (
            [v for v in tf.global_variables() if id(v) not in cache_var_ids]
            if cache_var_ids
            else None
        )
        model_saver = tf.train.Saver(var_list=saver_vars)
        sess_config = compute.build_session_config(plan, cfg)
        rng = _init_rng(args.seed, prev_state)
        prefetcher = None
        gen = None
        if not use_resident_gpu:
            raw_gen = dataset.iter_batches(args.batch_size, rng=rng, chunk_size=args.chunk_size)
            prefetcher = (
                None
                if getattr(args, "no_prefetch", False)
                else utils.PrefetchIterator(raw_gen, maxsize=64)
            )
            gen = prefetcher if prefetcher is not None else raw_gen
        save_images = not bool(getattr(args, "no_plots", False))
        eval_every = int(getattr(args, "eval_every", 100))
        plot_every = int(getattr(args, "plot_every", 100))
        last_saved_iter = start_step if resume_ckpt else -1
        reporter = console.ProgressReporter(
            label="Training",
            total=args.iters,
            unit="iter",
            interval_seconds=1.0,
            component="train",
        )

        console.task("Opening TensorFlow session...", component="train")
        try:
            with tf.Session(config=sess_config) as session:
                if resume_ckpt:
                    console.task(
                        f"Restoring checkpoint {resume_ckpt} (resuming at iteration {start_step:,})...",
                        component="ckpt",
                    )
                    model_saver.restore(session, resume_ckpt)
                    if gpu_dataset_vars:
                        session.run([v.initializer for v in gpu_dataset_vars])
                    console.ok(
                        f"Checkpoint restored; continuing from iteration {start_step:,} to {args.iters:,}.",
                        component="ckpt",
                    )
                else:
                    console.task("Initializing model variables...", component="train")
                    session.run(tf.global_variables_initializer())
                    console.ok(
                        "Variables initialized; starting training loop (first iteration warms up kernels).",
                        component="train",
                    )

                # Compile C++ callables once to eliminate per-call feed_dict hashing overhead.
                if hasattr(session, "make_callable"):
                    gen_step = session.make_callable(graph["gen_train_op"])
                    if use_resident_gpu:
                        disc_only_step = session.make_callable(graph["disc_train_op"])
                        disc_cost_step = session.make_callable(
                            [graph["disc_cost"], graph["disc_train_op"]]
                        )
                    else:
                        disc_only_step = session.make_callable(
                            graph["disc_train_op"],
                            feed_list=[graph["real_inputs_discrete"]],
                        )
                        disc_cost_step = session.make_callable(
                            [graph["disc_cost"], graph["disc_train_op"]],
                            feed_list=[graph["real_inputs_discrete"]],
                        )
                    console.info(
                        "Compiled fast session callables (async critic steps + single cost fetch/iter).",
                        component="speed",
                    )
                else:
                    def gen_step():
                        return session.run(graph["gen_train_op"])

                    def disc_only_step(batch=None):
                        if use_resident_gpu:
                            return session.run(graph["disc_train_op"])
                        return session.run(
                            graph["disc_train_op"],
                            feed_dict={graph["real_inputs_discrete"]: batch},
                        )

                    def disc_cost_step(batch=None):
                        if use_resident_gpu:
                            return session.run([graph["disc_cost"], graph["disc_train_op"]])
                        return session.run(
                            [graph["disc_cost"], graph["disc_train_op"]],
                            feed_dict={graph["real_inputs_discrete"]: batch},
                        )

                def generate_samples():
                    samples = session.run(graph["fake_inputs"])
                    token_indices = np.argmax(samples, axis=2)
                    return utils.decode_samples(token_indices, inv_charmap, strip_padding=False)

                def save_checkpoint(step: int) -> None:
                    nonlocal last_saved_iter
                    ckpt_path = os.path.join(
                        args.output_dir, "checkpoints", f"checkpoint_{step}.ckpt"
                    )
                    console.task(
                        f"Saving checkpoint at iteration {step:,} -> {ckpt_path}",
                        component="ckpt",
                    )
                    model_saver.save(session, ckpt_path)
                    save_training_state(
                        args.output_dir,
                        _build_state_dict(args, step, ckpt_path, len(charmap), cache_dir, rng),
                    )
                    console.ok(
                        f"Saved checkpoint_{step}.ckpt and {TRAINING_STATE_NAME}",
                        component="ckpt",
                    )
                    last_saved_iter = step

                iteration = start_step
                critic_iters = args.critic_iters
                diag_start = None
                try:
                    for iteration in range(start_step, args.iters):
                        start_time = time.time()

                        # Train generator
                        if iteration > 0:
                            gen_step()

                        # Train critic: keep sub-steps 0..k-2 async (no scalar GPU->CPU sync).
                        if use_resident_gpu:
                            for _ in range(critic_iters - 1):
                                disc_only_step()
                            disc_cost_val, _ = disc_cost_step()
                        else:
                            for _ in range(critic_iters - 1):
                                disc_only_step(next(gen))  # type: ignore[arg-type]
                            disc_cost_val, _ = disc_cost_step(next(gen))  # type: ignore[arg-type]

                        if not np.isfinite(disc_cost_val):
                            console.warn(
                                f"Non-finite critic cost ({disc_cost_val}) at iteration {iteration}",
                                component="train",
                            )

                        iter_time = time.time() - start_time
                        lib.plot.plot("time", iter_time)
                        lib.plot.plot("train disc cost", float(disc_cost_val))
                        reporter.maybe_report(
                            iteration + 1,
                            extra=f"disc_cost={disc_cost_val:.4f} | {iter_time * 1000:.1f}ms/iter",
                            force=(iteration == start_step),
                        )

                        # Print projected total wall time right after warmup (iter start_step + 5).
                        if iteration == start_step + 1:
                            diag_start = time.monotonic()
                        elif iteration == start_step + 6 and diag_start is not None:
                            dt = max(1e-6, time.monotonic() - diag_start)
                            avg_ms = (dt / 5.0) * 1000.0
                            est_total_s = (args.iters - (iteration + 1)) * (dt / 5.0)
                            console.info(
                                f"Measured steady speed: {avg_ms:.1f} ms/iter "
                                f"({5.0 / dt:.1f} iter/s) | est. remaining {console.format_duration(est_total_s)}",
                                component="speed",
                            )
                            if plan.num_gpus > 1:
                                console.info(
                                    "Multi-GPU note: compare ms/iter against --device gpu on this small Conv1D model; "
                                    "cross-GPU PCIe sync can exceed compute gains unless --batch-size is large.",
                                    component="speed",
                                )

                        if iteration % eval_every == 0 and iteration > 0:
                            t_eval = time.monotonic()
                            console.info(
                                f"Evaluating and saving samples at iteration {iteration:,}...",
                                component="eval",
                            )
                            _log_iteration_samples(
                                args, iteration, generate_samples, true_char_ngram_lms
                            )
                            console.debug(
                                f"Eval completed in {(time.monotonic() - t_eval) * 1000:.0f} ms",
                                component="eval",
                            )

                        if iteration % args.save_every == 0 and iteration > 0:
                            save_checkpoint(iteration)

                        if iteration % plot_every == 0:
                            lib.plot.flush(save_images=save_images)

                        lib.plot.tick()

                    if last_saved_iter != args.iters:
                        save_checkpoint(args.iters)
                    lib.plot.flush(save_images=save_images)
                    console.ok(
                        f"Training completed ({args.iters:,} iterations).", component="train"
                    )
                except KeyboardInterrupt:
                    console.warn(
                        f"Training interrupted at iteration {iteration:,}; saving resume checkpoint & logs...",
                        component="train",
                    )
                    if iteration > start_step and last_saved_iter != iteration:
                        save_checkpoint(iteration)
                    lib.plot.flush(save_images=save_images)
        finally:
            if prefetcher is not None:
                prefetcher.close()


def main(argv: Optional[list[str]] = None) -> int:
    # Configure logging immediately so every startup step is visible on console and logfile.
    args = parse_args(argv)
    console.configure_from_args(args)
    console.info("Starting PassGAN trainer...", component="train")
    try:
        train(args)
    finally:
        console.close_logger()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
