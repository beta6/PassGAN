"""Generate password samples from a trained PassGAN checkpoint.

Supports single-device, multi-GPU, multi-CPU, combined CPU+GPU (``all``),
and pull-based multi-computer LAN coordinator execution without modifying
the underlying PassGAN model.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import Callable, Optional, Sequence

import numpy as np

import compute
import console
import distributed
import tflib as lib
import utils


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse and validate CLI arguments for password sampling."""
    parser = argparse.ArgumentParser(
        description="Generate password samples using a trained PassGAN model."
    )

    parser.add_argument(
        "--input-dir",
        "-i",
        required=True,
        dest="input_dir",
        help="Trained model directory (the --output-dir used during training).",
    )
    parser.add_argument(
        "--checkpoint",
        "-c",
        required=True,
        dest="checkpoint",
        help="Model checkpoint prefix to restore (e.g., pretrained/checkpoints/195000.ckpt).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="samples.txt",
        help="File path to write generated samples to (default: samples.txt).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to --output instead of overwriting it.",
    )
    parser.add_argument(
        "--num-samples",
        "-n",
        type=int,
        default=1000000,
        dest="num_samples",
        help="Exact number of password samples to generate (default: 1000000).",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=None,
        dest="batch_size",
        help="Batch size per generation step (default: 64; 16 with --low-memory; use --auto-batch-size to tune to hardware).",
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
        help="Maximum password length; must match training (default: 10).",
    )
    parser.add_argument(
        "--layer-dim",
        "-d",
        type=int,
        default=128,
        dest="layer_dim",
        help="Hidden layer dimensionality; must match training (default: 128).",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=None,
        dest="flush_every",
        help="Write buffered samples to disk every N batches (default: 1000; 10 with --low-memory).",
    )
    parser.add_argument(
        "--low-memory",
        action="store_true",
        dest="low_memory",
        help="Conservative defaults for low-resource hosts (batch_size=16, flush_every=10, capped CPU threads).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible sampling.",
    )

    compute.add_compute_args(parser)
    distributed.add_lan_coordinator_args(parser, include_sampling=True)
    console.add_log_args(parser)

    args = parser.parse_args(argv)

    if args.low_memory:
        if args.batch_size is None:
            args.batch_size = 16
        if args.flush_every is None:
            args.flush_every = 10
        if getattr(args, "cpu_threads", None) is None:
            args.cpu_threads = min(4, os.cpu_count() or 1)
        if getattr(args, "inter_op_threads", None) is None:
            args.inter_op_threads = 2
    else:
        if args.batch_size is None:
            args.batch_size = 64
        if args.flush_every is None:
            args.flush_every = 1000

    if args.num_samples <= 0:
        parser.error("--num-samples must be a positive integer.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be a positive integer.")
    if args.seq_length <= 0:
        parser.error("--seq-length must be a positive integer.")
    if args.layer_dim <= 0:
        parser.error("--layer-dim must be a positive integer.")
    if args.flush_every <= 0:
        parser.error("--flush-every must be a positive integer.")

    try:
        compute.compute_config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    distributed.validate_lan_args(parser, args)

    if not os.path.isdir(args.input_dir):
        parser.error(f'"{args.input_dir}" folder doesn\'t exist')

    if args.checkpoint.endswith(".meta"):
        parser.error(
            f'Pass the checkpoint prefix without ".meta" (e.g., "{args.checkpoint[:-5]}").'
        )
    if not os.path.isfile(args.checkpoint + ".meta"):
        parser.error(f'"{args.checkpoint}.meta" file doesn\'t exist')
    if not os.path.isfile(args.checkpoint + ".index"):
        parser.error(f'"{args.checkpoint}.index" file doesn\'t exist')

    for filename in ("charmap.pickle", "inv_charmap.pickle"):
        path = os.path.join(args.input_dir, filename)
        if not os.path.isfile(path):
            parser.error(
                f"{filename} doesn't exist in {args.input_dir}, "
                "are you sure that directory is a trained model directory?"
            )

    if os.path.isdir(args.output):
        parser.error(f'Output path "{args.output}" is a directory, expected a file path.')

    return args


def getmaps(args: argparse.Namespace):
    """Load and validate character maps from ``args.input_dir``."""
    return utils.load_charmaps(args.input_dir)


def _write_samples(handle, samples: Sequence[str]) -> None:
    if samples:
        handle.write("\n".join(samples) + "\n")
        handle.flush()


def generate_with_session(
    session,
    fake_inputs,
    inv_charmap: Sequence[str],
    num_samples: int,
    batch_size: int,
    flush_every: int,
    on_chunk: Callable[[list[str]], None],
    log_label: Optional[str] = None,
) -> int:
    """Run ``session`` until exactly ``num_samples`` passwords are passed to ``on_chunk``."""
    total_batches = math.ceil(num_samples / batch_size)
    written = 0
    buffered: list[str] = []
    then = time.time()
    # Emit live progress every second even between large disk flushes so output never stalls silently.
    reporter = (
        console.ProgressReporter(
            label="Sampling",
            total=num_samples,
            unit="pw",
            interval_seconds=1.0,
            component="sample",
        )
        if log_label
        else None
    )

    if log_label:
        console.info(
            f"Generating {num_samples:,} passwords in {total_batches:,} batches "
            f"(first GPU/CPU batch may take a moment to warm up)...",
            component="sample",
        )

    for batch_idx in range(total_batches):
        raw_samples = session.run(fake_inputs)
        token_indices = np.argmax(raw_samples, axis=2)
        remaining = num_samples - written - len(buffered)
        if remaining < len(token_indices):
            token_indices = token_indices[:remaining]

        decoded = utils.decode_samples(token_indices, inv_charmap, strip_padding=True)
        buffered.extend(decoded)  # type: ignore[arg-type]

        if reporter is not None:
            generated_so_far = written + len(buffered)
            # Always confirm the very first batch finished so users know kernels warmed up.
            reporter.maybe_report(
                generated_so_far,
                extra=f"batch {batch_idx + 1:,}/{total_batches:,}",
                force=(batch_idx == 0),
            )

        if (batch_idx + 1) % flush_every == 0:
            flushed = len(buffered)
            on_chunk(buffered)
            written += flushed
            # Replace list instead of .clear() so callbacks retaining chunk references stay valid.
            buffered = []
            if log_label:
                elapsed = time.time() - then
                console.ok(
                    f"Flushed {flushed:,} samples to {log_label} in {elapsed:.2f}s "
                    f"(written {written:,}/{num_samples:,})",
                    component="sample",
                )
                then = time.time()

    if buffered:
        flushed = len(buffered)
        on_chunk(buffered)
        written += flushed
        buffered = []
        if log_label:
            console.ok(
                f"Flushed final {flushed:,} samples to {log_label} (total {written:,})",
                component="sample",
            )

    return written


def _prepare_session_and_graph(
    args: argparse.Namespace, vocab_size: int, cfg: compute.ComputeConfig
):
    # Lazy TF import keeps CLI validation fast; inform users because import takes a few seconds.
    console.task(
        "Importing TensorFlow and resolving compute devices (may take a few seconds)...",
        component="sample",
    )
    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    plan = compute.resolve_devices(cfg)
    console.info(plan.summary(), component="compute")
    compute.check_memory_budget(
        args.batch_size, args.seq_length, args.layer_dim, vocab_size, training=False
    )

    if args.seed is not None:
        console.info(f"Using deterministic seed: {args.seed}", component="sample")
        np.random.seed(args.seed)
        tf.set_random_seed(args.seed)

    lib.delete_all_params()
    lib.delete_param_aliases()
    tf.reset_default_graph()

    fake_inputs = compute.build_multi_device_sample_graph(
        args.batch_size,
        args.seq_length,
        args.layer_dim,
        vocab_size,
        plan,
        fast_gpu_conv=cfg.fast_gpu_conv,
    )
    gen_params = lib.params_with_name("Generator")
    saver = tf.train.Saver(var_list=gen_params)
    sess_config = compute.build_session_config(plan, cfg)
    return tf, saver, fake_inputs, sess_config


def _generate_lan_coordinator(args: argparse.Namespace, charmap, inv_charmap) -> int:
    cfg = compute.compute_config_from_args(args)
    include_local = not getattr(args, "no_lan_include_local", False)

    with distributed.SamplingCoordinatorServer(
        output_path=args.output,
        total_samples=args.num_samples,
        seq_length=args.seq_length,
        layer_dim=args.layer_dim,
        batch_size=args.batch_size,
        shard_size=args.lan_shard_size,
        lease_seconds=args.lan_lease_seconds,
        host=args.lan_host,
        port=args.lan_port,
        auth_token=args.lan_token,
        append=args.append,
        base_seed=args.seed,
        adaptive_shards=bool(getattr(args, "lan_adaptive_shards", False)),
    ) as coord:
        start = time.time()
        console.get_logger().banner(
            "PassGAN LAN Sampling Coordinator",
            f"Listening at {coord.url} (bind={args.lan_host}:{coord.address[1]}) | "
            f"target={args.num_samples:,} | shard={args.lan_shard_size:,} | local_worker={include_local}",
        )
        reporter = console.ProgressReporter(
            label="LAN sampling",
            total=args.num_samples,
            unit="pw",
            interval_seconds=2.0,
            component="lan",
        )

        try:
            if include_local:
                tf, saver, fake_inputs, sess_config = _prepare_session_and_graph(
                    args, len(charmap), cfg
                )
                with tf.Session(config=sess_config) as session:
                    console.task(f"Restoring checkpoint {args.checkpoint}...", component="sample")
                    saver.restore(session, args.checkpoint)
                    console.ok(f"Checkpoint loaded: {args.checkpoint}", component="sample")
                    while not coord.queue.is_done:
                        shard = coord.queue.acquire("coordinator-local")
                        if shard is None:
                            st = coord.queue.status()
                            reporter.maybe_report(
                                st["completed_samples"],
                                extra=f"waiting on {st['in_flight_shards']} remote shard(s)",
                            )
                            if coord.wait_until_done(timeout=0.5):
                                break
                            continue
                        console.task(
                            f"Local worker generating shard #{shard.shard_id} ({shard.num_samples:,} samples)...",
                            component="local",
                        )
                        lines: list[str] = []
                        generate_with_session(
                            session,
                            fake_inputs,
                            inv_charmap,
                            shard.num_samples,
                            args.batch_size,
                            args.flush_every,
                            on_chunk=lines.extend,
                        )
                        coord.submit_result(shard.shard_id, lines)
                        st = coord.queue.status()
                        reporter.maybe_report(
                            st["completed_samples"],
                            extra=f"shard #{shard.shard_id} done | in_flight={st['in_flight_shards']}",
                            force=True,
                        )
            else:
                console.info("Coordinator-only mode: waiting for LAN workers to join...", component="lan")
                while not coord.wait_until_done(timeout=2.0):
                    st = coord.queue.status()
                    reporter.maybe_report(
                        st["completed_samples"],
                        extra=f"in_flight={st['in_flight_shards']} workers={st['workers_seen']}",
                        force=True,
                    )
        except KeyboardInterrupt:
            console.warn("Coordinator interrupted; completed shards are already saved.", component="lan")

        final = coord.queue.status()
        console.ok(
            f"Finished generating {final['completed_samples']:,} samples in "
            f"{console.format_duration(time.time() - start)} -> {args.output}",
            component="sample",
        )
        return int(final["completed_samples"])


def generate(args: argparse.Namespace) -> int:
    """Restore a checkpoint and generate exactly ``args.num_samples`` passwords."""
    console.get_logger().banner(
        "PassGAN Password Sampling",
        f"model={args.input_dir} | target={args.num_samples:,} | batch={args.batch_size} | "
        f"seq={args.seq_length} | out={args.output}",
    )
    console.task(f"Loading character maps from {args.input_dir}...", component="sample")
    charmap, inv_charmap = getmaps(args)

    cfg = compute.compute_config_from_args(args)
    if getattr(args, "auto_batch_size", False):
        hw = compute.detect_hardware()
        plan_preview = compute.resolve_devices(cfg, hardware=hw)
        args.batch_size = compute.auto_select_batch_size(
            plan=plan_preview,
            hardware=hw,
            seq_length=args.seq_length,
            layer_dim=args.layer_dim,
            vocab_size=len(charmap),
            training=False,
            gpu_memory_fraction=cfg.gpu_memory_fraction,
            max_dataset_rows=args.num_samples,
        )
    if getattr(args, "lan_coordinator", False):
        return _generate_lan_coordinator(args, charmap, inv_charmap)
    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    mode = "a" if args.append else "w"
    console.info(
        f"Output mode: {'append' if args.append else 'overwrite'} -> {args.output}",
        component="sample",
    )

    tf, saver, fake_inputs, sess_config = _prepare_session_and_graph(
        args, len(charmap), cfg
    )
    start = time.time()
    with tf.Session(config=sess_config) as session:
        console.task(f"Restoring checkpoint {args.checkpoint}...", component="sample")
        saver.restore(session, args.checkpoint)
        console.ok(f"Checkpoint loaded: {args.checkpoint}", component="sample")
        console.task("Starting password generation...", component="sample")
        with open(args.output, mode, encoding="utf-8") as out_file:
            written = generate_with_session(
                session,
                fake_inputs,
                inv_charmap,
                args.num_samples,
                args.batch_size,
                args.flush_every,
                on_chunk=lambda chunk: _write_samples(out_file, chunk),
                log_label=args.output,
            )

    console.ok(
        f"Finished generating {written:,} samples in "
        f"{console.format_duration(time.time() - start)} -> {args.output}",
        component="sample",
    )
    return written


def main(argv: Optional[list[str]] = None) -> int:
    # Announce startup immediately before argument/file checks so console is never silent.
    args = parse_args(argv)
    console.configure_from_args(args)
    console.info("Starting PassGAN sampler...", component="sample")
    try:
        generate(args)
    finally:
        console.close_logger()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
