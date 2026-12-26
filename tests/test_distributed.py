"""Unit tests for distributed.py and cluster.py (live loopback LAN tests, zero TF needed)."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cluster  # noqa: E402
import distributed  # noqa: E402


class TestBinarySerialization(unittest.TestCase):
    def test_pack_unpack_roundtrip_and_compression(self):
        arrays = [
            ("Generator.Input.W", np.arange(12, dtype=np.float32).reshape(3, 4)),
            ("batches", np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)),
            ("scalar", np.array(3.5, dtype=np.float64)),
        ]
        for compress in (False, True):
            frame = distributed.pack_arrays(arrays, compress=compress, require_finite=True)
            decoded = distributed.unpack_arrays(frame, require_finite=True)
            self.assertEqual(len(decoded), len(arrays))
            for (n1, a1), (n2, a2) in zip(arrays, decoded):
                self.assertEqual(n1, n2)
                self.assertEqual(a1.dtype, a2.dtype)
                self.assertEqual(a1.shape, a2.shape)
                np.testing.assert_array_equal(a1, a2)

    def test_pack_unpack_rejects_invalid_and_non_finite(self):
        with self.assertRaises(ValueError):
            distributed.pack_arrays([("bad", np.array(["a", "b"]))])  # object/str rejected
        with self.assertRaises(ValueError):
            distributed.pack_arrays([("nan", np.array([1.0, np.nan], dtype=np.float32))], require_finite=True)
        with self.assertRaises(ValueError):
            distributed.unpack_arrays(b"\x00\x01")
        with self.assertRaises(ValueError):
            distributed.pack_arrays(
                [("big", np.zeros((100,), dtype=np.float32))], max_payload_bytes=32
            )

        valid = distributed.pack_arrays([("x", np.ones((4,), dtype=np.float32))])
        with self.assertRaises(ValueError):
            distributed.unpack_arrays(valid[:-2])  # truncated body
        with self.assertRaises(ValueError):
            distributed.unpack_arrays(valid, max_payload_bytes=16)


class TestShardQueue(unittest.TestCase):
    def test_acquire_complete_idempotent_and_lease_recovery(self):
        now = [0.0]
        q = distributed.ShardQueue(
            total_samples=10, shard_size=4, lease_seconds=5.0, base_seed=100, clock=lambda: now[0]
        )
        s0 = q.acquire("w1")
        s1 = q.acquire("w2")
        s2 = q.acquire("w3")
        self.assertIsNotNone(s0)
        self.assertIsNotNone(s1)
        self.assertIsNotNone(s2)
        assert s0 and s1 and s2
        self.assertEqual([s0.num_samples, s1.num_samples, s2.num_samples], [4, 4, 2])
        self.assertEqual([s0.seed, s1.seed, s2.seed], [100, 101, 102])
        self.assertIsNone(q.acquire("w4"))

        # Wrong sample count rejected.
        with self.assertRaises(ValueError):
            q.complete(s0.shard_id, 3)

        # Complete s0; duplicate completion returns False without double-counting.
        self.assertTrue(q.complete(s0.shard_id, 4))
        self.assertFalse(q.complete(s0.shard_id, 4))

        # Expire leases on s1 and s2 -> reassigned to new worker.
        now[0] = 6.0
        re_s1 = q.acquire("w-backup")
        self.assertIsNotNone(re_s1)
        assert re_s1
        self.assertEqual(re_s1.shard_id, s1.shard_id)
        q.release(re_s1.shard_id)
        re_s1_again = q.acquire("w-backup-2")
        assert re_s1_again
        self.assertEqual(re_s1_again.shard_id, s1.shard_id)

        self.assertTrue(q.complete(s1.shard_id, 4))
        self.assertTrue(q.complete(s2.shard_id, 2))
        self.assertTrue(q.is_done)
        self.assertEqual(q.status()["completed_samples"], 10)


class TestSamplingLAN(unittest.TestCase):
    def test_end_to_end_multi_worker_sampling_and_auth(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "lan_samples.txt")
            token = "secret-lan-token-123"
            with distributed.SamplingCoordinatorServer(
                output_path=out_path,
                total_samples=25,
                seq_length=8,
                layer_dim=16,
                batch_size=4,
                shard_size=6,
                host="127.0.0.1",
                port=0,
                auth_token=token,
                base_seed=10,
            ) as coord:
                # Wrong/missing token must get 401.
                bad_client = distributed.SamplingWorkerClient(coord.url, auth_token="wrong")
                with self.assertRaises(RuntimeError):
                    bad_client.fetch_task()

                # Health endpoint remains accessible.
                st_code, _hdrs, _body = distributed._http_request(coord.url, "GET", "/health")
                self.assertEqual(st_code, 200)

                counts = [0, 0]
                errors = []

                def run_worker(idx: int):
                    try:
                        client = distributed.SamplingWorkerClient(
                            coord.url,
                            auth_token=token,
                            worker_id=f"w{idx}",
                            poll_interval=0.05,
                        )
                        counts[idx] = client.run(
                            lambda task: [
                                f"w{idx}-s{task['shard_id']}-{k}"
                                for k in range(task["num_samples"])
                            ]
                        )
                    except Exception as exc:
                        errors.append(exc)

                t1 = threading.Thread(target=run_worker, args=(0,))
                t2 = threading.Thread(target=run_worker, args=(1,))
                t1.start()
                t2.start()
                self.assertTrue(coord.wait_until_done(timeout=5.0))
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)

                self.assertEqual(errors, [])
                self.assertEqual(sum(counts), 25)

            with open(out_path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
            self.assertEqual(len(lines), 25)
            self.assertEqual(len(set(lines)), 25)


class TestGradientAggregatorAndTrainingLAN(unittest.TestCase):
    def test_gradient_aggregator_weighted_average_and_guards(self):
        agg = distributed.GradientAggregator(min_submissions=2)
        ready, info = agg.add(
            "gpu", 0, sample_count=30, disc_cost=2.0, grads=[("g", np.array([1.0, 2.0], dtype=np.float32))]
        )
        self.assertFalse(ready)
        self.assertIsNone(info)

        # Duplicate worker in same step rejected.
        with self.assertRaises(RuntimeError):
            agg.add("gpu", 0, 10, 1.0, [("g", np.array([0.0, 0.0], dtype=np.float32))])

        # Stale/future step rejected.
        with self.assertRaises(RuntimeError):
            agg.add("cpu", 99, 10, 1.0, [("g", np.array([0.0, 0.0], dtype=np.float32))])

        # Non-finite rejected.
        with self.assertRaises(ValueError):
            agg.add("cpu", 0, 10, 1.0, [("g", np.array([np.inf, 0.0], dtype=np.float32))])

        ready, info = agg.add(
            "cpu", 0, sample_count=10, disc_cost=6.0, grads=[("g", np.array([5.0, 10.0], dtype=np.float32))]
        )
        self.assertTrue(ready)
        assert info is not None
        self.assertEqual(agg.step, 1)
        self.assertEqual(info["total_samples"], 40)
        # (30/40)*2 + (10/40)*6 = 1.5 + 1.5 = 3.0
        self.assertAlmostEqual(info["disc_cost"], 3.0, places=5)
        # (30/40)*[1,2] + (10/40)*[5,10] = [2.0, 4.0]
        np.testing.assert_allclose(info["grads"][0][1], np.array([2.0, 4.0], dtype=np.float32))

    def test_end_to_end_two_worker_training_coordinator(self):
        weights = [("Generator.Input.W:0", np.array([10.0, 20.0], dtype=np.float32))]
        applied_steps = []
        step_lock = threading.Lock()

        def batch_provider(critic_iters: int, batch_size: int) -> np.ndarray:
            return np.full((critic_iters, batch_size, 4), 1, dtype=np.int32)

        def get_weights():
            return [(n, a.copy()) for n, a in weights]

        def apply_step(info):
            with step_lock:
                applied_steps.append(info)
                grad = dict(info["grads"])["gen:Generator.Input.W:0"]
                weights[0] = (weights[0][0], weights[0][1] - grad)

        cfg = {"seq_length": 4, "layer_dim": 8, "vocab_size": 5, "batch_size": 2, "critic_iters": 2}
        with distributed.TrainingCoordinatorServer(
            config=cfg,
            batch_provider=batch_provider,
            get_weights=get_weights,
            apply_step=apply_step,
            total_iters=2,
            min_workers=2,
            host="127.0.0.1",
            port=0,
            auth_token="train-secret",
        ) as coord:
            # Unauthorized request fails.
            bad = distributed.TrainingWorkerClient(coord.url, auth_token="nope")
            with self.assertRaises(RuntimeError):
                bad.register()

            errors = []
            step_barrier = threading.Barrier(2, timeout=5.0)

            def run_worker(wid: str, grad_val: float, sample_count: int):
                try:
                    c = distributed.TrainingWorkerClient(
                        coord.url, auth_token="train-secret", worker_id=wid
                    )
                    reg = c.register()
                    self.assertEqual(reg["config"]["batch_size"], 2)
                    for _ in range(2):
                        meta, batches, w = c.fetch_task()
                        if meta.get("done"):
                            break
                        self.assertIsNotNone(batches)
                        self.assertEqual(batches.shape, (2, 2, 4))
                        # First fetch (and after every version bump) delivers weights.
                        self.assertIsNotNone(w)
                        grads = [
                            ("gen:Generator.Input.W:0", np.array([grad_val, grad_val], dtype=np.float32))
                        ]
                        status, _resp = c.submit_grads(
                            step=int(meta["step"]),
                            sample_count=sample_count,
                            disc_cost=1.0,
                            grads=grads,
                        )
                        self.assertEqual(status, 200)
                        step_barrier.wait()
                except Exception as exc:
                    errors.append(exc)

            # Barrier between workers so both submit to step 0 then step 1 cleanly.
            w1 = threading.Thread(target=run_worker, args=("gpu-node", 1.0, 3))
            w2 = threading.Thread(target=run_worker, args=("cpu-node", 5.0, 1))
            w1.start()
            w2.start()
            # Ensure coordinator completes step 0 and wait briefly for step 1.
            self.assertTrue(coord.wait_until_done(timeout=5.0))
            w1.join(timeout=5.0)
            w2.join(timeout=5.0)

            self.assertEqual(errors, [])
            self.assertEqual(len(applied_steps), 2)
            # Weighted avg grad per step: (3*1 + 1*5)/4 = 2.0; after 2 steps: [10-4, 20-4] = [6, 16]
            np.testing.assert_allclose(weights[0][1], np.array([6.0, 16.0], dtype=np.float32))

            # Submitting stale step 0 returns 409 Conflict.
            stale_client = distributed.TrainingWorkerClient(
                coord.url, auth_token="train-secret", worker_id="late"
            )
            status, _resp = stale_client.submit_grads(
                0, 2, 1.0, [("gen:Generator.Input.W:0", np.array([1.0, 1.0], dtype=np.float32))]
            )
            self.assertEqual(status, 409)


class TestClusterCLI(unittest.TestCase):
    def test_parse_args_train_and_sample(self):
        t_args = cluster.parse_args(
            [
                "worker",
                "--task",
                "train",
                "--coordinator",
                "http://192.168.1.50:8765",
                "--device",
                "all",
                "--gpu-weight",
                "1.5",
                "--cpu-weight",
                "0.3",
                "--token",
                "abc",
            ]
        )
        self.assertEqual(t_args.task, "train")
        self.assertEqual(t_args.device, "all")
        self.assertEqual(t_args.token, "abc")

        pretrained_dir = os.path.join(REPO_ROOT, "pretrained")
        ckpt = os.path.join(pretrained_dir, "checkpoints", "195000.ckpt")
        if os.path.isfile(ckpt + ".meta"):
            s_args = cluster.parse_args(
                [
                    "worker",
                    "--task",
                    "sample",
                    "--coordinator",
                    "http://192.168.1.50:8765",
                    "-i",
                    pretrained_dir,
                    "-c",
                    ckpt,
                    "--device",
                    "multi-cpu",
                    "--num-cpus",
                    "2",
                ]
            )
            self.assertEqual(s_args.task, "sample")
            self.assertEqual(s_args.num_cpus, 2)

        with mock.patch("sys.stderr", new_callable=io.StringIO):
            for bad in (
                ["worker", "--task", "sample", "--coordinator", "http://127.0.0.1:8765"],
                ["worker", "--task", "train", "--coordinator", "ftp://127.0.0.1:8765"],
                ["worker", "--task", "train", "--coordinator", "http://127.0.0.1:8765", "--timeout", "0"],
            ):
                with self.assertRaises(SystemExit, msg=f"Should reject {bad}"):
                    cluster.parse_args(bad)


if __name__ == "__main__":
    unittest.main()
