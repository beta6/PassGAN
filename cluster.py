"""CLI worker node for multi-computer LAN PassGAN sampling and training."""

from __future__ import annotations

import argparse
import os
import threading
import time
from typing import Optional

import numpy as np

import compute
import distributed
import sample
import tflib as lib
import utils


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse and validate arguments for ``cluster.py`` worker nodes."""
    parser = argparse.ArgumentParser(
        description="Run a LAN worker contributing CPU and/or GPU power to a PassGAN coordinator."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    worker_p = subparsers.add_parser("worker", help="Start a sampling or training worker.")
    worker_p.add_argument(
        "--task",
        choices=("sample", "train"),
        required=True,
        help="Work type to execute: 'sample' or 'train'.",
    )
    worker_p.add_argument(
        "--coordinator",
        required=True,
        help="Coordinator base URL (e.g., http://192.168.1.10:8765).",
    )
    worker_p.add_argument(
        "--worker-id",
        default=None,
        dest="worker_id",
        help="Optional stable worker identifier.",
    )
    worker_p.add_argument(
        "--token",
        default=os.environ.get(distributed.ENV_LAN_TOKEN),
        help=f"Optional Bearer auth token (or set {distributed.ENV_LAN_TOKEN}).",
    )
    worker_p.add_argument(
        "--input-dir",
        "-i",
        default=None,
        dest="input_dir",
        help="(sample task) Local model directory containing charmap/inv_charmap.",
    )
    worker_p.add_argument(
        "--checkpoint",
        "-c",
        default=None,
        dest="checkpoint",
        help="(sample task) Local checkpoint prefix matching the coordinator model.",
    )
    worker_p.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=None,
        dest="batch_size",
        help="Optional batch-size override for sampling worker.",
    )
    worker_p.add_argument(
        "--flush-every",
        type=int,
        default=1000,
        dest="flush_every",
        help="Internal batch flush cadence for sampling worker (default: 1000).",
    )
    worker_p.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP request timeout in seconds (default: 120).",
    )
    compute.add_compute_args(worker_p)

    args = parser.parse_args(argv)

    if not args.coordinator.startswith(("http://", "https://")):
        parser.error("--coordinator must start with http:// or https://.")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0.")
    if args.flush_every <= 0:
        parser.error("--flush-every must be > 0.")
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be > 0.")

    try:
        compute.compute_config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    if args.command == "worker" and args.task == "sample":
        if not args.input_dir or not args.checkpoint:
            parser.error("Sample workers require --input-dir and --checkpoint.")
        if not os.path.isdir(args.input_dir):
            parser.error(f'"{args.input_dir}" folder does not exist.')
        if not os.path.isfile(args.checkpoint + ".meta"):
            parser.error(f'"{args.checkpoint}.meta" does not exist.')
        if not os.path.isfile(args.checkpoint + ".index"):
            parser.error(f'"{args.checkpoint}.index" does not exist.')

    return args


def run_sample_worker(args: argparse.Namespace) -> int:
    """Connect to a sampling coordinator and process shards on local devices."""
    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    cfg = compute.compute_config_from_args(args)
    plan = compute.resolve_devices(cfg)
    print(f"[worker:sample] {plan.summary()}")

    charmap, inv_charmap = utils.load_charmaps(args.input_dir)
    client = distributed.SamplingWorkerClient(
        coordinator_url=args.coordinator,
        auth_token=args.token,
        worker_id=args.worker_id,
        timeout=args.timeout,
    )

    cached_key = None
    session = None
    fake_inputs = None

    def close_session() -> None:
        nonlocal session
        if session is not None:
            session.close()
            session = None

    def gen_shard(task: dict) -> list[str]:
        nonlocal cached_key, session, fake_inputs
        batch_size = int(args.batch_size or task["batch_size"])
        seq_len = int(task["seq_length"])
        layer_dim = int(task["layer_dim"])
        key = (batch_size, seq_len, layer_dim)

        if key != cached_key or session is None:
            close_session()
            lib.delete_all_params()
            lib.delete_param_aliases()
            tf.reset_default_graph()
            fake_inputs = compute.build_multi_device_sample_graph(
                batch_size, seq_len, layer_dim, len(charmap), plan
            )
            saver = tf.train.Saver(var_list=lib.params_with_name("Generator"))
            sess_cfg = compute.build_session_config(plan, cfg)
            session = tf.Session(config=sess_cfg)
            saver.restore(session, args.checkpoint)
            cached_key = key

        if task.get("seed") is not None:
            np.random.seed(int(task["seed"]))

        out_lines: list[str] = []
        sample.generate_with_session(
            session,
            fake_inputs,
            inv_charmap,
            int(task["num_samples"]),
            batch_size,
            args.flush_every,
            on_chunk=out_lines.extend,
        )
        return out_lines

    stop_event = threading.Event()
    try:
        total = client.run(gen_shard, stop_event=stop_event)
        print(f"[worker:sample] completed {total} samples.")
        return total
    except KeyboardInterrupt:
        stop_event.set()
        print("\n[worker:sample] stopped by user.")
        return 0
    finally:
        close_session()


def run_train_worker(args: argparse.Namespace) -> int:
    """Connect to a training coordinator and compute gradients on local devices."""
    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    cfg = compute.compute_config_from_args(args)
    plan = compute.resolve_devices(cfg)
    print(f"[worker:train] {plan.summary()}")

    client = distributed.TrainingWorkerClient(
        coordinator_url=args.coordinator,
        auth_token=args.token,
        worker_id=args.worker_id,
        weight=sum(plan.weights),
        device_summary=plan.summary(),
        timeout=args.timeout,
    )
    reg = client.register()
    tcfg = reg["config"]

    lib.delete_all_params()
    lib.delete_param_aliases()
    tf.reset_default_graph()

    graph = compute.build_multi_device_train_graph(
        batch_size=int(tcfg["batch_size"]),
        seq_length=int(tcfg["seq_length"]),
        layer_dim=int(tcfg["layer_dim"]),
        vocab_size=int(tcfg["vocab_size"]),
        lamb=float(tcfg["lamb"]),
        learning_rate=float(tcfg["learning_rate"]),
        plan=plan,
    )
    gen_params = graph["gen_params"]
    disc_params = graph["disc_params"]
    all_params = gen_params + disc_params

    with tf.device(plan.ps_device):
        assign_phs = {v.name: tf.placeholder(tf.float32, shape=v.shape) for v in all_params}
        assign_ops = [v.assign(assign_phs[v.name]) for v in all_params]

    gen_grad_tensors = [g for g, _v in graph["gen_grads_and_vars"]]
    disc_grad_tensors = [g for g, _v in graph["disc_grads_and_vars"]]
    sess_cfg = compute.build_session_config(plan, cfg)
    steps_done = 0

    with tf.Session(config=sess_cfg) as session:
        session.run(tf.global_variables_initializer())
        try:
            while True:
                meta, batches, weights = client.fetch_task()
                if meta.get("done"):
                    break
                if weights:
                    feed = {assign_phs[name]: arr for name, arr in weights if name in assign_phs}
                    session.run(assign_ops, feed_dict=feed)

                disc_accum = [
                    np.zeros(tuple(v.shape.as_list()), dtype=np.float64) for v in disc_params
                ]
                disc_costs = []
                for i in range(len(batches)):
                    d_cost, d_grads = session.run(
                        [graph["disc_cost"], disc_grad_tensors],
                        feed_dict={graph["real_inputs_discrete"]: batches[i]},
                    )
                    disc_costs.append(float(d_cost))
                    for idx, g_val in enumerate(d_grads):
                        disc_accum[idx] += g_val
                g_grads = session.run(gen_grad_tensors)

                n = float(len(batches))
                packed = [
                    (f"gen:{var.name}", np.asarray(g_val, dtype=np.float32))
                    for var, g_val in zip(gen_params, g_grads)
                ] + [
                    (f"disc:{var.name}", (d_sum / n).astype(np.float32))
                    for var, d_sum in zip(disc_params, disc_accum)
                ]
                status, resp = client.submit_grads(
                    step=int(meta["step"]),
                    sample_count=int(meta["sample_count"]),
                    disc_cost=float(np.mean(disc_costs)),
                    grads=packed,
                )
                if status == 200:
                    steps_done += 1
                    if resp.get("done"):
                        break
                elif status == 409:
                    # Step already moved forward; fetch latest task.
                    continue
                else:
                    raise RuntimeError(f"POST /train/grads failed ({status}): {resp}")
        except KeyboardInterrupt:
            print("\n[worker:train] stopped by user.")
        except Exception as exc:
            print(f"[worker:train] error: {exc}")
            time.sleep(1.0)
            raise

    print(f"[worker:train] finished after {steps_done} gradient submissions.")
    return steps_done


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.task == "sample":
        run_sample_worker(args)
    else:
        run_train_worker(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
