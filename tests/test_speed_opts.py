"""Unit tests for training speed optimizations (NCW layout, PrefetchIterator, super-batches, flags)."""

from __future__ import annotations

import io
import os
import pickle
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import compute  # noqa: E402
import tflib.ops.conv1d as conv1d  # noqa: E402
import tflib.plot as plot  # noqa: E402
import train  # noqa: E402
import utils  # noqa: E402


class TestSpeedOptimizations(unittest.TestCase):
    def test_conv1d_data_format_context_manager(self):
        self.assertEqual(conv1d.get_data_format(), "NWC")
        with conv1d.use_data_format("NCW"):
            self.assertEqual(conv1d.get_data_format(), "NCW")
            with self.assertRaises(RuntimeError):
                with conv1d.use_data_format("NWC"):
                    self.assertEqual(conv1d.get_data_format(), "NWC")
                    raise RuntimeError("boom")
            self.assertEqual(conv1d.get_data_format(), "NCW")
        self.assertEqual(conv1d.get_data_format(), "NWC")

        with self.assertRaises(ValueError):
            conv1d.set_data_format("NHWC")

    def test_plot_flush_no_images_still_saves_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            plot.reset(tmp)
            plot.plot("train disc cost", 1.25)
            with mock.patch.object(plot, "_get_pyplot") as mock_plt:
                plot.flush(save_images=False)
                mock_plt.assert_not_called()
            log_path = os.path.join(tmp, "log.pkl")
            self.assertTrue(os.path.isfile(log_path))
            with open(log_path, "rb") as f:
                data = pickle.load(f)
            self.assertEqual(data["train disc cost"], {0: 1.25})

    def test_prefetch_iterator_order_close_and_error_propagation(self):
        items = [np.array([[i]], dtype=np.int32) for i in range(10)]
        with utils.PrefetchIterator(iter(items), maxsize=3) as pref:
            out = [int(next(pref)[0, 0]) for _ in range(10)]
        self.assertEqual(out, list(range(10)))

        # Early close on infinite generator exits cleanly without hanging.
        def infinite():
            while True:
                yield np.zeros((2, 4), dtype=np.int32)

        pref_inf = utils.PrefetchIterator(infinite(), maxsize=2)
        _ = next(pref_inf)
        pref_inf.close()

        # Producer exceptions propagate to the consumer thread.
        def failing():
            yield np.ones((1,), dtype=np.int32)
            raise RuntimeError("producer failed")

        with utils.PrefetchIterator(failing(), maxsize=2) as pref_err:
            _ = next(pref_err)
            with self.assertRaises(RuntimeError):
                next(pref_err)

    def test_memory_super_batch_iter_batches(self):
        data = np.arange(100, dtype=np.uint8).reshape(25, 4)
        ds = utils.EncodedDataset(
            data=data,
            charmap={"unk": 0},
            inv_charmap=["unk"],
            sample_lines=[],
            storage="memory",
        )
        gen = ds.iter_batches(batch_size=5, rng=np.random.default_rng(0))
        epoch_rows = np.concatenate([next(gen) for _ in range(5)], axis=0)
        self.assertEqual(epoch_rows.shape, (25, 4))
        self.assertEqual(epoch_rows.dtype, np.int32)
        self.assertEqual(sorted(epoch_rows[:, 0].tolist()), sorted(data[:, 0].tolist()))

    def test_speed_cli_flags_and_run_params_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "train.txt")
            out_dir = os.path.join(tmp, "out")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write("password\n")

            args = train.parse_args(
                [
                    "-i", data_path,
                    "-o", out_dir,
                    "--eval-every", "1000",
                    "--plot-every", "500",
                    "--no-plots",
                    "--no-prefetch",
                    "--no-resident-gpu",
                    "--xla",
                    "--no-fast-conv",
                ]
            )
            self.assertEqual(args.eval_every, 1000)
            self.assertEqual(args.plot_every, 500)
            self.assertTrue(args.no_plots)
            self.assertTrue(args.no_prefetch)
            self.assertTrue(args.no_resident_gpu)
            self.assertTrue(args.xla)
            self.assertTrue(args.no_fast_conv)

            cfg = compute.compute_config_from_args(args)
            self.assertTrue(cfg.xla_jit)
            self.assertFalse(cfg.fast_gpu_conv)

            train.save_run_params(out_dir, args)
            loaded = train.load_run_params(out_dir)
            self.assertEqual(loaded["eval_every"], 1000)
            self.assertEqual(loaded["plot_every"], 500)
            self.assertTrue(loaded["no_plots"])
            self.assertTrue(loaded["no_resident_gpu"])
            self.assertTrue(loaded["xla"])

            # Verify multi-GPU and combined CPU+GPU keep parameters on /GPU:0 (avoiding PCIe bottleneck).
            hw_2g = compute.HardwareInfo(cpu_count=16, gpus=("/GPU:0", "/GPU:1"))
            for mode in ("auto", "multi-gpu", "all"):
                plan = compute.resolve_devices(compute.ComputeConfig(mode=mode), hw_2g)
                self.assertEqual(plan.ps_device, "/GPU:0", msg=f"mode={mode} should keep ps on /GPU:0")

            with mock.patch("sys.stderr", new_callable=io.StringIO):
                for bad in (
                    ["-i", data_path, "-o", out_dir, "--eval-every", "0"],
                    ["-i", data_path, "-o", out_dir, "--plot-every", "0"],
                ):
                    with self.assertRaises(SystemExit, msg=f"Should reject {bad}"):
                        train.parse_args(bad)


if __name__ == "__main__":
    unittest.main()
