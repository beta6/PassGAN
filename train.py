"""Train a PassGAN WGAN-GP model on a password wordlist.

Supports single-device, multi-GPU, multi-CPU, combined CPU+GPU (``all``),
and synchronous parameter-server LAN training without modifying the PassGAN
model architecture or checkpoint variable names.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import threading
import time
from typing import Dict, Iterator, Optional, Sequence, Tuple

import numpy as np

import compute
import console
import distributed
import tflib as lib
import tflib.plot
import utils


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
        help="Batch size (default: 64).",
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
        help="Keep the temporary .mmap dataset cache file after training finishes.",
    )

    compute.add_compute_args(parser)
    distributed.add_lan_coordinator_args(parser, include_training=True)
    console.add_log_args(parser)

    args = parser.parse_args(argv)

    if not os.path.isfile(args.training_data):
        parser.error(f'Training data file "{args.training_data}" does not exist.')
    if os.path.isfile(args.output_dir):
        parser.error(
            f'Output path "{args.output_dir}" is an existing file, expected a directory.'
        )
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

    lib.plot.reset(args.output_dir)
    model_saver = tf.train.Saver()
    sess_config = compute.build_session_config(plan, cfg)
    rng = np.random.default_rng(args.seed)
    gen = dataset.iter_batches(args.batch_size, rng=rng, chunk_size=args.chunk_size)
    gen_lock = threading.Lock()
    sess_lock = threading.Lock()
    last_saved_iter = -1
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
            console.ok(f"Saved checkpoint_{step}.ckpt", component="ckpt")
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
        ) as coord:
            console.get_logger().banner(
                "PassGAN LAN Training Coordinator",
                f"Listening at {coord.url} (bind={args.lan_host}:{coord.address[1]}) | "
                f"min_workers={args.lan_min_workers} | local_worker={include_local}",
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

                if last_saved_iter != args.iters and coord.is_done:
                    save_checkpoint(args.iters)
                lib.plot.flush()
                console.ok(f"LAN training finished at step {coord.step:,}.", component="train")
            except KeyboardInterrupt:
                console.warn(
                    f"LAN training interrupted at step {coord.step:,}; flushing logs.",
                    component="lan",
                )
                lib.plot.flush()


def train(args: argparse.Namespace) -> None:
    """Run PassGAN WGAN-GP training according to ``args``."""
    cfg = compute.compute_config_from_args(args)
    console.get_logger().banner(
        "PassGAN WGAN-GP Training",
        f"data={args.training_data} | out={args.output_dir} | iters={args.iters:,} | "
        f"batch={args.batch_size} | seq={args.seq_length} | device={args.device} | storage={args.storage}",
    )
    console.task(f"Preparing output directories under {args.output_dir}...", component="train")
    initdirs(args)

    hw = compute.detect_hardware()
    cache_dir = args.cache_dir or os.path.join(args.output_dir, ".cache")

    with utils.prepare_training_dataset(
        path=args.training_data,
        max_length=args.seq_length,
        max_vocab_size=args.max_vocab_size,
        encoding=args.encoding,
        storage=args.storage,
        cache_dir=cache_dir,
        max_dataset_ram_mb=args.max_dataset_ram_mb,
        available_ram_bytes=hw.available_ram_bytes,
        jsd_sample_size=args.jsd_sample_size,
        write_chunk_rows=args.chunk_size,
        seed=args.seed,
        keep_cache=args.keep_cache,
    ) as dataset:
        if dataset.num_lines < args.batch_size:
            raise ValueError(
                f"Loaded {dataset.num_lines} usable passwords, fewer than --batch-size ({args.batch_size})."
            )

        charmap = dataset.charmap
        inv_charmap = dataset.inv_charmap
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
                "Skipping baseline JSD evaluation (--jsd-sample-size 0).",
                component="eval",
            )
            true_char_ngram_lms = [
                utils.NgramLanguageModel(i + 1, [], tokenize=False) for i in range(4)
            ]

        compute.check_memory_budget(
            args.batch_size, args.seq_length, args.layer_dim, len(charmap), training=True
        )

        if getattr(args, "lan_coordinator", False):
            _train_lan_coordinator(args, dataset, true_char_ngram_lms, cfg)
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

        if args.seed is not None:
            console.info(f"Using deterministic seed: {args.seed}", component="train")
            np.random.seed(args.seed)
            tf.set_random_seed(args.seed)

        lib.delete_all_params()
        lib.delete_param_aliases()
        tf.reset_default_graph()

        graph = compute.build_multi_device_train_graph(
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            layer_dim=args.layer_dim,
            vocab_size=len(charmap),
            lamb=args.lamb,
            learning_rate=args.learning_rate,
            plan=plan,
        )
        console.info(f"Tower batch split: {graph['tower_sizes']}", component="compute")

        lib.plot.reset(args.output_dir)

        # Create a single Saver outside the loop to avoid growing the TF graph.
        model_saver = tf.train.Saver()
        sess_config = compute.build_session_config(plan, cfg)
        rng = np.random.default_rng(args.seed)
        gen = dataset.iter_batches(args.batch_size, rng=rng, chunk_size=args.chunk_size)
        last_saved_iter = -1
        reporter = console.ProgressReporter(
            label="Training",
            total=args.iters,
            unit="iter",
            interval_seconds=1.0,
            component="train",
        )

        console.task("Opening TensorFlow session...", component="train")
        with tf.Session(config=sess_config) as session:
            console.task("Initializing model variables...", component="train")
            session.run(tf.global_variables_initializer())
            console.ok(
                "Variables initialized; starting training loop (first iteration warms up kernels).",
                component="train",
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
                console.ok(f"Saved checkpoint_{step}.ckpt", component="ckpt")
                last_saved_iter = step

            iteration = 0
            try:
                for iteration in range(args.iters):
                    start_time = time.time()

                    # Train generator
                    if iteration > 0:
                        session.run(graph["gen_train_op"])

                    # Train critic
                    disc_cost_val = 0.0
                    for _ in range(args.critic_iters):
                        data_batch = next(gen)
                        disc_cost_val, _ = session.run(
                            [graph["disc_cost"], graph["disc_train_op"]],
                            feed_dict={graph["real_inputs_discrete"]: data_batch},
                        )

                    if not np.isfinite(disc_cost_val):
                        console.warn(
                            f"Non-finite critic cost ({disc_cost_val}) at iteration {iteration}",
                            component="train",
                        )

                    lib.plot.plot("time", time.time() - start_time)
                    lib.plot.plot("train disc cost", float(disc_cost_val))
                    reporter.maybe_report(
                        iteration + 1,
                        extra=f"disc_cost={disc_cost_val:.4f}",
                        force=(iteration == 0),
                    )

                    if iteration % 100 == 0 and iteration > 0:
                        console.info(
                            f"Evaluating and saving samples at iteration {iteration:,}...",
                            component="eval",
                        )
                        _log_iteration_samples(
                            args, iteration, generate_samples, true_char_ngram_lms
                        )

                    if iteration % args.save_every == 0 and iteration > 0:
                        save_checkpoint(iteration)

                    if iteration % 100 == 0:
                        lib.plot.flush()

                    lib.plot.tick()

                if last_saved_iter != args.iters:
                    save_checkpoint(args.iters)
                lib.plot.flush()
                console.ok(f"Training completed ({args.iters:,} iterations).", component="train")
            except KeyboardInterrupt:
                console.warn(
                    f"Training interrupted at iteration {iteration:,}; flushing logs.",
                    component="train",
                )
                lib.plot.flush()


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
