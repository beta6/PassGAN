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


class _FakeShape:
    def __init__(self, dims):
        self._dims = list(dims)

    def as_list(self):
        return list(self._dims)

    def is_fully_defined(self):
        return all(d is not None for d in self._dims)


class _FakeDType:
    def __init__(self, np_dtype):
        self.np_dtype = np.dtype(np_dtype)
        self.is_floating = np.issubdtype(self.np_dtype, np.floating)

    def __eq__(self, other):
        return isinstance(other, _FakeDType) and self.np_dtype == other.np_dtype

    def __hash__(self):
        return hash(self.np_dtype)


class _FakeTensor:
    def __init__(self, arr, device=""):
        self.arr = np.asarray(arr)
        self.dtype = _FakeDType(self.arr.dtype)
        self.shape = _FakeShape(self.arr.shape)
        self.device = device

    def __mul__(self, other):
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr * rhs, device=self.device)

    def __rmul__(self, other):
        lhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(lhs * self.arr, device=self.device)

    def __add__(self, other):
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr + rhs, device=self.device)

    def __sub__(self, other):
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr - rhs, device=self.device)

    def __neg__(self):
        return _FakeTensor(-self.arr, device=self.device)

    def __pow__(self, power):
        return _FakeTensor(self.arr ** power, device=self.device)


class _FakeIndexedSlices:
    def __init__(self, values, indices, dense_shape=None):
        self.values = values if isinstance(values, _FakeTensor) else _FakeTensor(values)
        self.indices = indices
        self.dense_shape = dense_shape


class _FakeTFModule:
    def __init__(self):
        self.float32 = _FakeDType(np.float32)
        self.float64 = _FakeDType(np.float64)
        self.int32 = _FakeDType(np.int32)
        self.device_stack = []
        self.concat_calls = 0
        self.add_n_calls = 0
        self.split_calls = 0
        self.gradients_kwargs = []
        self.compute_grads_kwargs = []
        self.tf32_calls = []

        outer = self

        class _DeviceCtx:
            def __init__(self, dev):
                self._dev = dev

            def __enter__(self):
                outer.device_stack.append(self._dev)

            def __exit__(self, *_exc):
                outer.device_stack.pop()

        self._DeviceCtx = _DeviceCtx

        class _Opt:
            def __init__(self, **_kwargs):
                pass

            def compute_gradients(self, loss, var_list=None, **kwargs):
                outer.compute_grads_kwargs.append(dict(kwargs))
                dev = outer.device_stack[-1] if outer.device_stack else ""
                return [
                    (_FakeTensor(np.full(v.shape.as_list(), 1.0, dtype=np.float32), dev), v)
                    for v in (var_list or [])
                ]

            def apply_gradients(self, gvs):
                return ("apply_op", len(gvs))

        self.train = types.SimpleNamespace(AdamOptimizer=_Opt)
        self.random = types.SimpleNamespace(
            uniform=lambda shape, minval=0.0, maxval=1.0: _FakeTensor(
                np.full(shape, 0.5, dtype=np.float32)
            )
        )
        self.IndexedSlices = _FakeIndexedSlices
        self.OptimizerOptions = types.SimpleNamespace(ON_1=1)

        class _GPUOptions:
            def __init__(self, allow_growth=True):
                self.allow_growth = allow_growth
                self.force_gpu_compatible = False
                self.per_process_gpu_memory_fraction = 1.0

        class _ConfigProto:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
                self.graph_options = types.SimpleNamespace(
                    optimizer_options=types.SimpleNamespace(global_jit_level=0)
                )

        self.GPUOptions = _GPUOptions
        self.ConfigProto = _ConfigProto
        self.config = types.SimpleNamespace(
            experimental=types.SimpleNamespace(
                enable_tensor_float_32_execution=lambda flag: self.tf32_calls.append(bool(flag))
            )
        )
        self.compat = types.SimpleNamespace(v1=self)

    def device(self, dev):
        return self._DeviceCtx(dev)

    def cast(self, val, dtype):
        arr = val.arr if isinstance(val, _FakeTensor) else np.asarray(val)
        return _FakeTensor(arr.astype(dtype.np_dtype))

    def reshape(self, tensor, shape):
        return _FakeTensor(tensor.arr.reshape(shape), device=tensor.device)

    def concat(self, tensors, axis=0):
        self.concat_calls += 1
        cur = self.device_stack[-1] if self.device_stack else ""
        return _FakeTensor(np.concatenate([t.arr for t in tensors], axis=axis), device=cur)

    def add_n(self, tensors):
        self.add_n_calls += 1
        cur = self.device_stack[-1] if self.device_stack else ""
        total = np.zeros_like(tensors[0].arr)
        for t in tensors:
            total = total + t.arr
        return _FakeTensor(total, device=cur)

    def split(self, tensor, num_or_size_splits, axis=0):
        self.split_calls += 1
        if isinstance(num_or_size_splits, int):
            return [
                _FakeTensor(chunk, device=tensor.device)
                for chunk in np.split(tensor.arr, num_or_size_splits, axis=axis)
            ]
        indices = np.cumsum(num_or_size_splits[:-1])
        return [
            _FakeTensor(chunk, device=tensor.device)
            for chunk in np.split(tensor.arr, indices, axis=axis)
        ]

    def one_hot(self, tensor, depth):
        return _FakeTensor(np.zeros((*tensor.shape.as_list(), depth), dtype=np.float32))

    def placeholder(self, dtype, shape, name=None):
        return _FakeTensor(np.zeros(shape, dtype=dtype.np_dtype))

    def reduce_mean(self, tensor):
        return _FakeTensor(np.asarray(np.mean(tensor.arr), dtype=np.float32))

    def reduce_sum(self, tensor, axis=None):
        np_axis = tuple(axis) if isinstance(axis, list) else axis
        return _FakeTensor(np.sum(tensor.arr, axis=np_axis).astype(np.float32))

    def square(self, tensor):
        return _FakeTensor(np.square(tensor.arr))

    def sqrt(self, tensor):
        return _FakeTensor(np.sqrt(tensor.arr))

    def gradients(self, ys, xs, **kwargs):
        self.gradients_kwargs.append(dict(kwargs))
        return [_FakeTensor(np.ones_like(x.arr)) for x in xs]


class TestMultiGpuOptimizations(unittest.TestCase):
    def _install_fake_tf(self):
        fake_tf = _FakeTFModule()
        prev_tf = sys.modules.get("tensorflow")
        prev_v1 = sys.modules.get("tensorflow.compat.v1")
        sys.modules["tensorflow"] = fake_tf
        sys.modules["tensorflow.compat.v1"] = fake_tf

        def _restore():
            if prev_tf is None:
                sys.modules.pop("tensorflow", None)
            else:
                sys.modules["tensorflow"] = prev_tf
            if prev_v1 is None:
                sys.modules.pop("tensorflow.compat.v1", None)
            else:
                sys.modules["tensorflow.compat.v1"] = prev_v1

        self.addCleanup(_restore)
        return fake_tf

    def test_average_gradients_packed_matches_unpacked_and_reduces_launches(self):
        fake_tf = self._install_fake_tf()
        rng = np.random.default_rng(7)
        t0_a = rng.standard_normal((4, 3)).astype(np.float32)
        t1_a = rng.standard_normal((4, 3)).astype(np.float32)
        t0_b = rng.standard_normal((5,)).astype(np.float32)
        t1_b = rng.standard_normal((5,)).astype(np.float32)
        t0_s = np.array(2.5, dtype=np.float32)
        t1_s = np.array(-0.5, dtype=np.float32)
        t0_f64 = rng.standard_normal((2, 2)).astype(np.float64)
        t1_f64 = rng.standard_normal((2, 2)).astype(np.float64)
        sparse_obj = _FakeIndexedSlices(values=[1.0], indices=[0])

        v_a, v_b, v_s, v_f64, v_none, v_sparse = ("a", "b", "s", "f64", "none", "sparse")
        tower_grads = [
            [
                (_FakeTensor(t0_a, "/GPU:0"), v_a),
                (_FakeTensor(t0_b, "/GPU:0"), v_b),
                (_FakeTensor(t0_s, "/GPU:0"), v_s),
                (_FakeTensor(t0_f64, "/GPU:0"), v_f64),
                (None, v_none),
                (sparse_obj, v_sparse),
            ],
            [
                (_FakeTensor(t1_a, "/GPU:1"), v_a),
                (_FakeTensor(t1_b, "/GPU:1"), v_b),
                (_FakeTensor(t1_s, "/GPU:1"), v_s),
                (_FakeTensor(t1_f64, "/GPU:1"), v_f64),
                (None, v_none),
                (None, v_sparse),
            ],
        ]

        # Packed equal weights: 1 concat per tower + 1 add_n for the whole float32 group.
        res_packed = compute.average_gradients(
            tower_grads,
            tower_weights=[1.0, 1.0],
            reduce_device="/GPU:0",
            pack_tensors=True,
            tower_devices=["/GPU:0", "/GPU:1"],
        )
        self.assertEqual(fake_tf.concat_calls, 2)
        self.assertEqual(fake_tf.add_n_calls, 2)  # 1 packed float32 group + 1 singleton float64
        np.testing.assert_allclose(res_packed[0][0].arr, 0.5 * (t0_a + t1_a), rtol=1e-6)
        np.testing.assert_allclose(res_packed[1][0].arr, 0.5 * (t0_b + t1_b), rtol=1e-6)
        np.testing.assert_allclose(res_packed[2][0].arr, 0.5 * (t0_s + t1_s), rtol=1e-6)
        self.assertEqual(res_packed[2][0].shape.as_list(), [])
        np.testing.assert_allclose(res_packed[3][0].arr, 0.5 * (t0_f64 + t1_f64), rtol=1e-12)
        self.assertIsNone(res_packed[4][0])
        self.assertIs(res_packed[5][1], v_sparse)
        self.assertIsInstance(res_packed[5][0], _FakeIndexedSlices)
        np.testing.assert_allclose(res_packed[5][0].values.arr, [0.5], rtol=1e-6)

        # Packed unequal weights match exact weighted average.
        fake_tf.concat_calls = 0
        fake_tf.add_n_calls = 0
        res_unequal = compute.average_gradients(
            tower_grads,
            tower_weights=[1.0, 0.25],
            reduce_device="/GPU:0",
            pack_tensors=True,
            tower_devices=["/GPU:0", "/GPU:1"],
        )
        w0, w1 = 0.8, 0.2
        np.testing.assert_allclose(res_unequal[0][0].arr, w0 * t0_a + w1 * t1_a, rtol=1e-6)
        np.testing.assert_allclose(res_unequal[1][0].arr, w0 * t0_b + w1 * t1_b, rtol=1e-6)

        # Unpacked path gives identical values without concat.
        fake_tf.concat_calls = 0
        fake_tf.add_n_calls = 0
        res_unpacked = compute.average_gradients(
            tower_grads,
            tower_weights=[1.0, 1.0],
            reduce_device="/GPU:0",
            pack_tensors=False,
        )
        self.assertEqual(fake_tf.concat_calls, 0)
        self.assertEqual(fake_tf.add_n_calls, 4)
        np.testing.assert_allclose(res_unpacked[0][0].arr, 0.5 * (t0_a + t1_a), rtol=1e-6)

    def test_build_multi_device_train_graph_colocates_and_skips_split(self):
        fake_tf = self._install_fake_tf()
        orig_gen = compute.models.Generator
        orig_disc = compute.models.Discriminator
        orig_params = compute.lib.params_with_name

        fake_params = [
            _FakeTensor(np.zeros((2, 2), dtype=np.float32)),
            _FakeTensor(np.zeros((3,), dtype=np.float32)),
        ]
        compute.models.Generator = lambda b, s, l, v: _FakeTensor(
            np.zeros((b, s, v), dtype=np.float32)
        )
        compute.models.Discriminator = lambda x, s, l, v: _FakeTensor(
            np.zeros((x.shape.as_list()[0], 1), dtype=np.float32)
        )
        compute.lib.params_with_name = lambda _name: fake_params
        self.addCleanup(setattr, compute.models, "Generator", orig_gen)
        self.addCleanup(setattr, compute.models, "Discriminator", orig_disc)
        self.addCleanup(setattr, compute.lib, "params_with_name", orig_params)

        hw = compute.HardwareInfo(cpu_count=8, gpus=("/GPU:0", "/GPU:1"))
        plan = compute.resolve_devices(compute.ComputeConfig(mode="multi-gpu"), hw)

        # Mismatched tower_real_inputs_tensors length fails loudly.
        with self.assertRaises(ValueError):
            compute.build_multi_device_train_graph(
                batch_size=8,
                seq_length=6,
                layer_dim=8,
                vocab_size=5,
                lamb=10.0,
                learning_rate=1e-4,
                plan=plan,
                tower_real_inputs_tensors=[_FakeTensor(np.zeros((8, 6), dtype=np.int32))],
            )

        # Per-tower local inputs skip cross-GPU tf.split (only average_gradients splits flat buffer).
        t0 = _FakeTensor(np.zeros((4, 6), dtype=np.int32), device="/GPU:0")
        t1 = _FakeTensor(np.zeros((4, 6), dtype=np.int32), device="/GPU:1")
        graph = compute.build_multi_device_train_graph(
            batch_size=8,
            seq_length=6,
            layer_dim=8,
            vocab_size=5,
            lamb=10.0,
            learning_rate=1e-4,
            plan=plan,
            tower_real_inputs_tensors=[t0, t1],
            pack_gradients=True,
        )
        self.assertEqual(graph["tower_sizes"], [4, 4])
        # All 2 towers pass colocate_gradients_with_ops=True to tf.gradients & compute_gradients.
        self.assertEqual(len(fake_tf.gradients_kwargs), 2)
        self.assertTrue(all(kw.get("colocate_gradients_with_ops") for kw in fake_tf.gradients_kwargs))
        self.assertEqual(len(fake_tf.compute_grads_kwargs), 4)
        self.assertTrue(
            all(kw.get("colocate_gradients_with_ops") for kw in fake_tf.compute_grads_kwargs)
        )
        # Packed concat ran for 2 towers * (gen + disc) + 1 tower_fakes concat = 5.
        self.assertEqual(fake_tf.concat_calls, 5)
        # Only 2 splits (unpacking gen + disc flat buffers); ZERO cross-GPU batch split.
        self.assertEqual(fake_tf.split_calls, 2)

    def test_configure_tf32_session_config_and_cli_flags(self):
        fake_tf = self._install_fake_tf()
        self.assertTrue(compute.configure_tf32(True))
        self.assertTrue(compute.configure_tf32(False))
        self.assertEqual(fake_tf.tf32_calls, [True, False])

        hw_gpu = compute.HardwareInfo(cpu_count=8, gpus=("/GPU:0", "/GPU:1"))
        plan_gpu = compute.resolve_devices(compute.ComputeConfig(mode="multi-gpu"), hw_gpu)
        cfg_gpu = compute.build_session_config(plan_gpu, compute.ComputeConfig(mode="multi-gpu"))
        self.assertTrue(cfg_gpu.gpu_options.force_gpu_compatible)

        hw_cpu = compute.HardwareInfo(cpu_count=4, gpus=())
        plan_cpu = compute.resolve_devices(compute.ComputeConfig(mode="cpu"), hw_cpu)
        cfg_cpu = compute.build_session_config(plan_cpu, compute.ComputeConfig(mode="cpu"))
        self.assertFalse(cfg_cpu.gpu_options.force_gpu_compatible)

        parser = argparse.ArgumentParser()
        compute.add_compute_args(parser)
        default_cfg = compute.compute_config_from_args(parser.parse_args([]))
        self.assertTrue(default_cfg.tf32)
        self.assertTrue(default_cfg.pack_gradients)

        off_cfg = compute.compute_config_from_args(
            parser.parse_args(["--no-tf32", "--no-grad-packing"])
        )
        self.assertFalse(off_cfg.tf32)
        self.assertFalse(off_cfg.pack_gradients)


if __name__ == "__main__":
    unittest.main()
