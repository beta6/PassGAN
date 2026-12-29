"""Unit tests for compute.py (hardware planning, batch splitting, memory guards, TF towers)."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
import types
import unittest
import warnings

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import compute  # noqa: E402
import sample  # noqa: E402
import tflib as lib  # noqa: E402
import train  # noqa: E402

HAS_TF = importlib.util.find_spec("tensorflow") is not None


class TestComputePlanning(unittest.TestCase):
    def setUp(self):
        self.hw_no_gpu = compute.HardwareInfo(
            cpu_count=8, gpus=(), total_ram_bytes=16 * 1024**3, available_ram_bytes=8 * 1024**3
        )
        self.hw_2_gpu = compute.HardwareInfo(
            cpu_count=16,
            gpus=("/physical_device:GPU:0", "/physical_device:GPU:1"),
            total_ram_bytes=32 * 1024**3,
            available_ram_bytes=16 * 1024**3,
        )

    def test_meminfo_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "meminfo")
            with open(path, "w", encoding="ascii") as f:
                f.write("MemTotal:       16384000 kB\n")
                f.write("MemFree:         2000000 kB\n")
                f.write("MemAvailable:    8192000 kB\n")
            hw = compute.detect_hardware(gpu_detector=lambda: ("GPU:0",), meminfo_path=path)
            self.assertEqual(hw.total_ram_bytes, 16384000 * 1024)
            self.assertEqual(hw.available_ram_bytes, 8192000 * 1024)
            self.assertEqual(hw.gpus, ("GPU:0",))

            hw_missing = compute.detect_hardware(
                gpu_detector=lambda: (), meminfo_path=os.path.join(tmp, "nope")
            )
            self.assertIsNone(hw_missing.total_ram_bytes)
            self.assertIsNone(hw_missing.available_ram_bytes)

    def test_resolve_auto_with_and_without_gpus(self):
        plan_cpu = compute.resolve_devices(compute.ComputeConfig(mode="auto"), self.hw_no_gpu)
        self.assertEqual(plan_cpu.devices[0].name, "/CPU:0")
        self.assertEqual(plan_cpu.tf_gpu_device_count, 0)
        self.assertFalse(plan_cpu.use_multi_device)

        plan_gpu = compute.resolve_devices(compute.ComputeConfig(mode="auto"), self.hw_2_gpu)
        self.assertEqual([d.name for d in plan_gpu.devices], ["/GPU:0", "/GPU:1"])
        self.assertEqual(plan_gpu.ps_device, "/GPU:0")
        self.assertTrue(plan_gpu.use_multi_device)

    def test_resolve_multi_cpu_and_cpu(self):
        plan_single = compute.resolve_devices(compute.ComputeConfig(mode="cpu"), self.hw_2_gpu)
        self.assertEqual([d.name for d in plan_single.devices], ["/CPU:0"])
        self.assertEqual(plan_single.tf_gpu_device_count, 0)

        plan_multi = compute.resolve_devices(
            compute.ComputeConfig(mode="multi-cpu", num_cpus=4), self.hw_no_gpu
        )
        self.assertEqual(
            [d.name for d in plan_multi.devices], ["/CPU:0", "/CPU:1", "/CPU:2", "/CPU:3"]
        )
        self.assertEqual(plan_multi.tf_cpu_device_count, 4)
        self.assertEqual(plan_multi.intra_op_threads, 2)

        plan_default_multi = compute.resolve_devices(
            compute.ComputeConfig(mode="multi-cpu"), self.hw_no_gpu
        )
        self.assertEqual(plan_default_multi.num_cpus, 4)

    def test_resolve_gpu_multi_gpu_and_all(self):
        with self.assertRaises(RuntimeError):
            compute.resolve_devices(compute.ComputeConfig(mode="gpu"), self.hw_no_gpu)
        with self.assertRaises(RuntimeError):
            compute.resolve_devices(compute.ComputeConfig(mode="multi-gpu"), self.hw_no_gpu)
        with self.assertRaises(RuntimeError):
            compute.resolve_devices(
                compute.ComputeConfig(mode="gpu", num_gpus=0), self.hw_2_gpu
            )

        plan_1g = compute.resolve_devices(
            compute.ComputeConfig(mode="multi-gpu", num_gpus=1), self.hw_2_gpu
        )
        self.assertEqual([d.name for d in plan_1g.devices], ["/GPU:0"])
        self.assertEqual(plan_1g.ps_device, "/GPU:0")

        plan_all = compute.resolve_devices(
            compute.ComputeConfig(mode="all", gpu_weight=1.0, cpu_weight=0.25, num_cpus=2),
            self.hw_2_gpu,
        )
        self.assertEqual(
            [d.name for d in plan_all.devices], ["/GPU:0", "/GPU:1", "/CPU:0", "/CPU:1"]
        )
        self.assertEqual(plan_all.weights, (1.0, 1.0, 0.25, 0.25))
        self.assertEqual(plan_all.ps_device, "/GPU:0")
        self.assertIn("mode=all", plan_all.summary())

        # Mode "all" on CPU-only machine still runs cleanly using CPU.
        plan_all_cpu_only = compute.resolve_devices(
            compute.ComputeConfig(mode="all"), self.hw_no_gpu
        )
        self.assertEqual([d.name for d in plan_all_cpu_only.devices], ["/CPU:0"])

    def test_validate_compute_config_rejects_bad_values(self):
        bad_configs = [
            compute.ComputeConfig(mode="tpu"),
            compute.ComputeConfig(num_gpus=-1),
            compute.ComputeConfig(num_cpus=0),
            compute.ComputeConfig(cpu_threads=0),
            compute.ComputeConfig(inter_op_threads=0),
            compute.ComputeConfig(gpu_weight=0.0),
            compute.ComputeConfig(cpu_weight=-0.5),
            compute.ComputeConfig(gpu_weight=float("nan")),
            compute.ComputeConfig(gpu_memory_fraction=0.0),
            compute.ComputeConfig(gpu_memory_fraction=1.5),
        ]
        for cfg in bad_configs:
            with self.assertRaises(ValueError, msg=f"Should reject {cfg}"):
                compute.validate_compute_config(cfg)

    def test_batch_splitting(self):
        self.assertEqual(compute.split_batch_even(10, 3), [4, 3, 3])
        self.assertEqual(compute.split_batch_even(0, 3), [0, 0, 0])
        with self.assertRaises(ValueError):
            compute.split_batch_even(-1, 2)
        with self.assertRaises(ValueError):
            compute.split_batch_even(10, 0)

        alloc = compute.split_batch_weighted(64, [1.0, 1.0, 0.25])
        self.assertEqual(sum(alloc), 64)
        self.assertGreater(alloc[0], alloc[2])

        # Every device gets >= 1 when total_size >= len(weights) even for tiny weight.
        alloc_min = compute.split_batch_weighted(4, [100.0, 100.0, 0.001])
        self.assertEqual(sum(alloc_min), 4)
        self.assertTrue(all(x >= 1 for x in alloc_min))

        # When total_size < len(weights), sum is exact and extra devices get 0.
        alloc_small = compute.split_batch_weighted(2, [1.0, 1.0, 0.5])
        self.assertEqual(sum(alloc_small), 2)

        with self.assertRaises(ValueError):
            compute.split_batch_weighted(10, [])
        with self.assertRaises(ValueError):
            compute.split_batch_weighted(10, [1.0, 0.0])

    def test_device_setter(self):
        setter = compute.make_device_setter("/GPU:1", "/CPU:0")
        self.assertEqual(setter(types.SimpleNamespace(type="VariableV2")), "/CPU:0")
        self.assertEqual(setter(types.SimpleNamespace(type="VarHandleOp")), "/CPU:0")
        self.assertEqual(setter(types.SimpleNamespace(type="Conv2D")), "/GPU:1")

    def test_memory_budget_check(self):
        est_train = compute.estimate_batch_memory_bytes(64, 10, 128, 95, training=True)
        est_sample = compute.estimate_batch_memory_bytes(64, 10, 128, 95, training=False)
        self.assertGreater(est_train, est_sample)

        tiny_hw = compute.HardwareInfo(cpu_count=2, gpus=(), available_ram_bytes=1024)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _est, _avail, ok = compute.check_memory_budget(
                64, 10, 128, 95, hardware=tiny_hw, training=True
            )
        self.assertFalse(ok)
        self.assertTrue(len(caught) >= 1)

        _est, _avail, ok_big = compute.check_memory_budget(
            64, 10, 128, 95, hardware=self.hw_2_gpu, training=True
        )
        self.assertTrue(ok_big)

    def test_cli_compute_and_lan_flags(self):
        parser = argparse.ArgumentParser()
        compute.add_compute_args(parser)
        args = parser.parse_args(
            [
                "--device",
                "all",
                "--num-cpus",
                "2",
                "--cpu-threads",
                "3",
                "--gpu-weight",
                "2.0",
                "--cpu-weight",
                "0.5",
                "--gpu-memory-fraction",
                "0.7",
                "--no-gpu-memory-growth",
            ]
        )
        cfg = compute.compute_config_from_args(args)
        self.assertEqual(cfg.mode, "all")
        self.assertEqual(cfg.num_cpus, 2)
        self.assertEqual(cfg.cpu_threads, 3)
        self.assertFalse(cfg.gpu_memory_growth)
        self.assertAlmostEqual(cfg.gpu_memory_fraction or 0.0, 0.7)

        # Ensure sample.parse_args and train.parse_args expose --device and --lan-coordinator.
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "train.txt")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write("password\n")
            t_args = train.parse_args(
                [
                    "-i",
                    data_path,
                    "-o",
                    os.path.join(tmp, "out"),
                    "--device",
                    "multi-cpu",
                    "--num-cpus",
                    "2",
                    "--lan-coordinator",
                    "--lan-port",
                    "9000",
                    "--lan-min-workers",
                    "2",
                ]
            )
            self.assertEqual(t_args.device, "multi-cpu")
            self.assertTrue(t_args.lan_coordinator)
            self.assertEqual(t_args.lan_min_workers, 2)

        pretrained_dir = os.path.join(REPO_ROOT, "pretrained")
        ckpt = os.path.join(pretrained_dir, "checkpoints", "195000.ckpt")
        if os.path.isfile(ckpt + ".meta"):
            s_args = sample.parse_args(
                [
                    "-i",
                    pretrained_dir,
                    "-c",
                    ckpt,
                    "--device",
                    "multi-cpu",
                    "--num-cpus",
                    "2",
                    "--lan-coordinator",
                    "--lan-shard-size",
                    "1024",
                ]
            )
            self.assertEqual(s_args.device, "multi-cpu")
            self.assertTrue(s_args.lan_coordinator)
            self.assertEqual(s_args.lan_shard_size, 1024)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed in this environment")
class TestComputeTensorFlowIntegration(unittest.TestCase):
    def setUp(self):
        import tensorflow.compat.v1 as tf

        tf.disable_v2_behavior()
        tf.reset_default_graph()
        lib.delete_all_params()
        lib.delete_param_aliases()

    def test_multi_cpu_sample_and_train_graphs(self):
        import tensorflow.compat.v1 as tf

        cfg = compute.ComputeConfig(mode="multi-cpu", num_cpus=2, cpu_threads=1)
        plan = compute.resolve_devices(cfg)
        sess_cfg = compute.build_session_config(plan, cfg)

        # Sampling graph across 2 CPU towers.
        fake = compute.build_multi_device_sample_graph(
            batch_size=5, seq_length=10, layer_dim=16, vocab_size=12, plan=plan
        )
        self.assertEqual(fake.shape.as_list(), [5, 10, 12])
        with tf.Session(config=sess_cfg) as sess:
            sess.run(tf.global_variables_initializer())
            out = sess.run(fake)
            self.assertEqual(out.shape, (5, 10, 12))
            self.assertTrue(np.all(np.isfinite(out)))

        # Training graph across 2 CPU towers preserving exact variable names.
        lib.delete_all_params()
        lib.delete_param_aliases()
        tf.reset_default_graph()
        graph = compute.build_multi_device_train_graph(
            batch_size=4,
            seq_length=10,
            layer_dim=16,
            vocab_size=12,
            lamb=10.0,
            learning_rate=1e-4,
            plan=plan,
        )
        self.assertEqual(graph["tower_sizes"], [2, 2])
        gen_names = [v.name for v in graph["gen_params"]]
        self.assertIn("Generator.Input.W:0", gen_names)
        with tf.Session(config=sess_cfg) as sess:
            sess.run(tf.global_variables_initializer())
            batch = np.zeros((4, 10), dtype=np.int32)
            d_cost, _ = sess.run(
                [graph["disc_cost"], graph["disc_train_op"]],
                feed_dict={graph["real_inputs_discrete"]: batch},
            )
            self.assertTrue(np.isfinite(d_cost))
            sess.run(graph["gen_train_op"])


if __name__ == "__main__":
    unittest.main()
