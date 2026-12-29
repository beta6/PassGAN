"""Unit tests for run_params.txt save/restore, VRAM auto-batch tuning, and adaptive LAN scaling."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cluster  # noqa: E402
import compute  # noqa: E402
import distributed  # noqa: E402
import sample  # noqa: E402
import train  # noqa: E402
import utils  # noqa: E402


def _touch_fake_ckpt(ckpt_prefix: str) -> None:
    os.makedirs(os.path.dirname(ckpt_prefix), exist_ok=True)
    for suffix in (".meta", ".index", ".data-00000-of-00001"):
        with open(ckpt_prefix + suffix, "wb") as f:
            f.write(b"ckpt")


class TestVramAndAutoBatch(unittest.TestCase):
    def test_parse_nvidia_smi_csv(self):
        csv_text = (
            "NVIDIA GeForce RTX 4090, 24564, 23000\n"
            "\n"
            "NVIDIA RTX 3060, 12288, 10000\n"
            "malformed line\n"
        )
        names, totals, frees = compute.parse_nvidia_smi_csv(csv_text)
        self.assertEqual(names, ("NVIDIA GeForce RTX 4090", "NVIDIA RTX 3060"))
        self.assertEqual(totals, (24564 * 1024 * 1024, 12288 * 1024 * 1024))
        self.assertEqual(frees, (23000 * 1024 * 1024, 10000 * 1024 * 1024))

    def test_detect_hardware_with_nvidia_smi(self):
        hw = compute.detect_hardware(
            nvidia_smi_query=lambda: (
                ("RTX 4090",),
                (24564 * 1024**2,),
                (22000 * 1024**2,),
            ),
            meminfo_path="/nonexistent-meminfo",
        )
        self.assertEqual(hw.gpu_names, ("RTX 4090",))
        self.assertEqual(len(hw.gpus), 1)
        self.assertEqual(hw.gpu_memory_free_bytes, (22000 * 1024**2,))

    def test_auto_select_batch_size_respects_vram_ram_and_dataset(self):
        hw_big_gpu = compute.HardwareInfo(
            cpu_count=16,
            gpus=("/GPU:0",),
            total_ram_bytes=32 * 1024**3,
            available_ram_bytes=24 * 1024**3,
            gpu_memory_total_bytes=(24 * 1024**3,),
            gpu_memory_free_bytes=(22 * 1024**3,),
        )
        plan_gpu = compute.resolve_devices(compute.ComputeConfig(mode="gpu"), hw_big_gpu)
        b_sample = compute.auto_select_batch_size(
            plan_gpu, hw_big_gpu, seq_length=10, layer_dim=128, vocab_size=95, training=False
        )
        self.assertGreaterEqual(b_sample, 4096)
        self.assertEqual(b_sample & (b_sample - 1), 0)  # power of two

        b_train = compute.auto_select_batch_size(
            plan_gpu, hw_big_gpu, seq_length=10, layer_dim=128, vocab_size=95, training=True
        )
        self.assertEqual(b_train, 512)

        # Cap to small dataset size.
        b_capped = compute.auto_select_batch_size(
            plan_gpu,
            hw_big_gpu,
            seq_length=10,
            layer_dim=128,
            vocab_size=95,
            training=True,
            max_dataset_rows=100,
        )
        self.assertEqual(b_capped, 64)

        # Small CPU-only machine with tight RAM chooses safe smaller batch.
        hw_small_cpu = compute.HardwareInfo(
            cpu_count=4, gpus=(), total_ram_bytes=2 * 1024**3, available_ram_bytes=512 * 1024**2
        )
        plan_cpu = compute.resolve_devices(compute.ComputeConfig(mode="cpu"), hw_small_cpu)
        b_cpu = compute.auto_select_batch_size(
            plan_cpu, hw_small_cpu, seq_length=10, layer_dim=128, vocab_size=95, training=True
        )
        self.assertLessEqual(b_cpu, 256)


class TestRunParamsPersistence(unittest.TestCase):
    def test_defaults_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "train.txt")
            with open(data, "w", encoding="utf-8") as f:
                f.write("password\n")
            args = train.parse_args(["-i", data, "-o", os.path.join(tmp, "out")])
            self.assertEqual(args.batch_size, 64)
            self.assertEqual(args.seq_length, 10)
            self.assertEqual(args.layer_dim, 128)
            self.assertEqual(args.critic_iters, 10)
            self.assertEqual(args.lamb, 10.0)
            self.assertEqual(args.learning_rate, 1e-4)
            self.assertEqual(args.iters, 200000)
            self.assertEqual(args.save_every, 5000)

    def test_save_load_and_resume_with_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "run")
            cache_dir = os.path.join(out_dir, ".cache")
            data = os.path.join(tmp, "raw.txt")
            ckpt = os.path.join(out_dir, "checkpoints", "checkpoint_100.ckpt")
            with open(data, "w", encoding="utf-8") as f:
                f.write("alpha\nbeta\ngamma\n")
            _touch_fake_ckpt(ckpt)
            with open(os.path.join(out_dir, "checkpoints", "checkpoint"), "w", encoding="utf-8") as f:
                f.write('model_checkpoint_path: "checkpoint_100.ckpt"\n')

            with utils.prepare_training_dataset(
                path=data, max_length=11, cache_dir=cache_dir, keep_cache=True, persistent_cache=True
            ) as ds:
                utils.save_charmaps(out_dir, ds.charmap, ds.inv_charmap)

            orig = train.parse_args(
                [
                    "-i", data,
                    "-o", out_dir,
                    "--batch-size", "128",
                    "--seq-length", "11",
                    "--layer-dim", "256",
                    "--critic-iters", "5",
                    "--lambda", "7.5",
                    "--learning-rate", "0.0002",
                    "--iters", "200",
                    "--save-every", "50",
                    "--device", "multi-cpu",
                    "--num-cpus", "2",
                    "--storage", "disk",
                    "--auto-batch-size",
                ]
            )
            params_path = train.save_run_params(out_dir, orig)
            self.assertTrue(os.path.isfile(params_path))
            loaded = train.load_run_params(out_dir)
            self.assertEqual(loaded["batch_size"], 128)
            self.assertEqual(loaded["seq_length"], 11)
            self.assertEqual(loaded["layer_dim"], 256)
            self.assertTrue(loaded["auto_batch_size"])

            # Delete raw data to prove resume needs only output_dir files.
            os.unlink(data)

            # Resume with NO repeated flags -> restores all saved params from run_params.txt.
            resumed = train.parse_args(["-o", out_dir, "--resume"])
            self.assertEqual(resumed.batch_size, 128)
            self.assertEqual(resumed.seq_length, 11)
            self.assertEqual(resumed.layer_dim, 256)
            self.assertEqual(resumed.critic_iters, 5)
            self.assertAlmostEqual(resumed.lamb, 7.5)
            self.assertAlmostEqual(resumed.learning_rate, 0.0002)
            self.assertEqual(resumed.iters, 200)
            self.assertEqual(resumed.device, "multi-cpu")
            self.assertEqual(resumed.num_cpus, 2)
            self.assertEqual(resumed.storage, "disk")

            # Explicit CLI flag (--iters 500) overrides saved text file while keeping the rest.
            extended = train.parse_args(["-o", out_dir, "--resume", "--iters", "500"])
            self.assertEqual(extended.iters, 500)
            self.assertEqual(extended.batch_size, 128)
            self.assertEqual(extended.seq_length, 11)

            # Malformed run_params.txt fails cleanly.
            with open(params_path, "w", encoding="utf-8") as f:
                f.write("not_a_key_value_line\n")
            with self.assertRaises(ValueError):
                train.load_run_params(out_dir)


class TestAdaptiveLANCoordination(unittest.TestCase):
    def test_adaptive_shard_queue_and_rate_scaling(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "adaptive.txt")
            with distributed.SamplingCoordinatorServer(
                output_path=out_path,
                total_samples=100,
                seq_length=6,
                layer_dim=8,
                batch_size=4,
                shard_size=20,
                host="127.0.0.1",
                port=0,
                adaptive_shards=True,
            ) as coord:
                coord.record_worker_rate("fast-gpu", 1000.0)
                coord.record_worker_rate("slow-cpu", 100.0)
                fast_sz = coord.recommend_shard_size("fast-gpu")
                slow_sz = coord.recommend_shard_size("slow-cpu")
                self.assertGreater(fast_sz, slow_sz)

                w_fast = distributed.SamplingWorkerClient(coord.url, worker_id="fast-gpu")
                _d, t1 = w_fast.fetch_task()
                assert t1 is not None
                w_fast.submit_result(t1["shard_id"], ["a"] * t1["num_samples"], throughput=1200.0)

                st_code, _h, body = distributed._http_request(coord.url, "GET", "/status")
                self.assertEqual(st_code, 200)
                self.assertIn(b"worker_rates", body)
                self.assertIn(b"total_samples_per_sec", body)

                # Drain remaining adaptive shards.
                while True:
                    done, task = w_fast.fetch_task()
                    if done:
                        break
                    assert task is not None
                    w_fast.submit_result(task["shard_id"], ["b"] * task["num_samples"])

            with open(out_path, "r", encoding="utf-8") as f:
                self.assertEqual(len(f.read().splitlines()), 100)

    def test_compressed_training_coordinator_roundtrip(self):
        weights = [("Generator.Input.W:0", np.ones((8, 8), dtype=np.float32))]
        with distributed.TrainingCoordinatorServer(
            config={"seq_length": 4, "layer_dim": 8, "vocab_size": 5, "batch_size": 2, "critic_iters": 1},
            batch_provider=lambda c, b: np.zeros((c, b, 4), dtype=np.int32),
            get_weights=lambda: weights,
            apply_step=lambda _info: None,
            total_iters=1,
            min_workers=1,
            host="127.0.0.1",
            port=0,
            compress=True,
        ) as coord:
            client = distributed.TrainingWorkerClient(coord.url, worker_id="w-comp")
            meta, batches, w = client.fetch_task()
            self.assertFalse(meta["done"])
            assert batches is not None and w is not None
            self.assertEqual(batches.shape, (1, 2, 4))
            np.testing.assert_array_equal(w[0][1], weights[0][1])

    def test_new_cli_flags_exposed(self):
        pretrained_dir = os.path.join(REPO_ROOT, "pretrained")
        ckpt = os.path.join(pretrained_dir, "checkpoints", "195000.ckpt")
        if os.path.isfile(ckpt + ".meta"):
            s_args = sample.parse_args(
                ["-i", pretrained_dir, "-c", ckpt, "--auto-batch-size", "--lan-adaptive-shards"]
            )
            self.assertTrue(s_args.auto_batch_size)
            self.assertTrue(s_args.lan_adaptive_shards)

        w_args = cluster.parse_args(
            ["worker", "--task", "sample", "--coordinator", "http://127.0.0.1:8765", "-i", pretrained_dir, "-c", ckpt, "--auto-batch-size"]
        )
        self.assertTrue(w_args.auto_batch_size)


if __name__ == "__main__":
    unittest.main()
