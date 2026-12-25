"""Train a PassGAN WGAN-GP model on a password wordlist.

Supports single-device, multi-GPU, multi-CPU, combined CPU+GPU (``all``),
and synchronous parameter-server LAN training without modifying the PassGAN
model architecture or checkpoint variable names.
"""

from __future__ import annotations

import argparse
import math
import os
import threading
import time
from typing import Dict, Iterator, Optional, Sequence, Tuple

import numpy as np

import compute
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

    compute.add_compute_args(parser)
    distributed.add_lan_coordinator_args(parser, include_training=True)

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

    while True:
        indices = generator.permutation(len(data))
        for start in range(0, len(data) - batch_size + 1, batch_size):
            batch_indices = indices[start : start + batch_size]
            yield np.array(
                [[charmap.get(c, unk_idx) for c in data[idx]] for idx in batch_indices],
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
            print(f"validation set JSD for n={i + 1}: {jsd}")
    else:
        print(
            "Dataset too small for a held-out validation split; skipping baseline JSD report."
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
    lines: Sequence[str],
    charmap: Dict[str, int],
    inv_charmap: list[str],
    true_char_ngram_lms: Sequence[utils.NgramLanguageModel],
    cfg: compute.ComputeConfig,
) -> None:
    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    plan = compute.resolve_devices(cfg)
    print(f"[compute] coordinator {plan.summary()}")

    if args.seed is not None:
        np.random.seed(args.seed)
        tf.set_random_seed(args.seed)

    lib.delete_all_params()
    lib.delete_param_aliases()
    tf.reset_default_graph()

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
    gen = inf_train_gen(lines, args.batch_size, charmap, rng=rng)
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
            with sess_lock:
                model_saver.save(session, ckpt_path)
            last_saved_iter = step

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
            print(
                f"[lan] training coordinator listening at {coord.url} "
                f"(bind={args.lan_host}:{coord.address[1]}, min_workers={args.lan_min_workers}, "
                f"local_worker={include_local})"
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
                    coord.wait_until_done()

                if last_saved_iter != args.iters and coord.is_done:
                    save_checkpoint(args.iters)
                lib.plot.flush()
            except KeyboardInterrupt:
                print(f"\n[lan] training interrupted at step {coord.step}; flushing logs.")
                lib.plot.flush()


def train(args: argparse.Namespace) -> None:
    """Run PassGAN WGAN-GP training according to ``args``."""
    cfg = compute.compute_config_from_args(args)
    initdirs(args)

    lines, charmap, inv_charmap = utils.load_dataset(
        path=args.training_data,
        max_length=args.seq_length,
        max_vocab_size=args.max_vocab_size,
        encoding=args.encoding,
        seed=args.seed,
    )

    if len(lines) < args.batch_size:
        raise ValueError(
            f"Loaded {len(lines)} usable passwords, fewer than --batch-size ({args.batch_size})."
        )

    savemaps(args, charmap, inv_charmap)
    true_char_ngram_lms = _compute_validation_jsd(lines, args.batch_size)

    compute.check_memory_budget(
        args.batch_size, args.seq_length, args.layer_dim, len(charmap), training=True
    )

    if getattr(args, "lan_coordinator", False):
        _train_lan_coordinator(args, lines, charmap, inv_charmap, true_char_ngram_lms, cfg)
        return

    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()

    plan = compute.resolve_devices(cfg)
    print(f"[compute] {plan.summary()}")

    if args.seed is not None:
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
    print(f"[compute] tower batch split: {graph['tower_sizes']}")

    lib.plot.reset(args.output_dir)

    # Create a single Saver outside the loop to avoid growing the TF graph.
    model_saver = tf.train.Saver()
    sess_config = compute.build_session_config(plan, cfg)
    rng = np.random.default_rng(args.seed)
    gen = inf_train_gen(lines, args.batch_size, charmap, rng=rng)
    last_saved_iter = -1

    with tf.Session(config=sess_config) as session:
        session.run(tf.global_variables_initializer())

        def generate_samples():
            samples = session.run(graph["fake_inputs"])
            token_indices = np.argmax(samples, axis=2)
            return utils.decode_samples(token_indices, inv_charmap, strip_padding=False)

        def save_checkpoint(step: int) -> None:
            nonlocal last_saved_iter
            ckpt_path = os.path.join(
                args.output_dir, "checkpoints", f"checkpoint_{step}.ckpt"
            )
            model_saver.save(session, ckpt_path)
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
                    print(
                        f"[warning] non-finite critic cost ({disc_cost_val}) "
                        f"at iteration {iteration}"
                    )

                lib.plot.plot("time", time.time() - start_time)
                lib.plot.plot("train disc cost", float(disc_cost_val))

                if iteration % 100 == 0 and iteration > 0:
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
        except KeyboardInterrupt:
            print(f"\nTraining interrupted at iteration {iteration}; flushing logs.")
            lib.plot.flush()


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
