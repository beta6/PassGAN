"""Unit tests for resumable training state, persistent disk dataset cache, and plot history."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import distributed  # noqa: E402
import tflib.plot as plot  # noqa: E402
import train  # noqa: E402
import utils  # noqa: E402

HAS_TF = importlib.util.find_spec("tensorflow") is not None


def _touch_fake_ckpt(ckpt_prefix: str) -> None:
    os.makedirs(os.path.dirname(ckpt_prefix), exist_ok=True)
    for suffix in (".meta", ".index", ".data-00000-of-00001"):
        with open(ckpt_prefix + suffix, "wb") as f:
            f.write(b"ckpt")


class TestResumeHelpers(unittest.TestCase):
    def test_parse_checkpoint_step(self):
        self.assertEqual(train.parse_checkpoint_step("out/checkpoints/checkpoint_5000.ckpt"), 5000)
        self.assertEqual(train.parse_checkpoint_step("pretrained/checkpoints/195000.ckpt"), 195000)
        self.assertIsNone(train.parse_checkpoint_step("out/checkpoints/latest.ckpt"))

    def test_save_and_load_training_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(train.load_training_state(tmp))
            state = {"step": 1200, "seq_length": 10, "layer_dim": 128, "vocab_size": 95}
            path = train.save_training_state(tmp, state)
            self.assertTrue(os.path.isfile(path))
            loaded = train.load_training_state(tmp)
            assert loaded is not None
            self.assertEqual(loaded["step"], 1200)
            self.assertIn("updated_at", loaded)

            # Corrupt JSON raises ValueError.
            with open(path, "w", encoding="utf-8") as f:
                f.write("{broken")
            with self.assertRaises(ValueError):
                train.load_training_state(tmp)

    def test_resolve_resume_checkpoint_sources_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = os.path.join(tmp, "checkpoints")
            ckpt_200 = os.path.join(ckpt_dir, "checkpoint_200.ckpt")
            ckpt_500 = os.path.join(ckpt_dir, "checkpoint_500.ckpt")
            _touch_fake_ckpt(ckpt_200)
            _touch_fake_ckpt(ckpt_500)

            # Fallback to TensorFlow's checkpoints/checkpoint index file.
            with open(os.path.join(ckpt_dir, "checkpoint"), "w", encoding="utf-8") as f:
                f.write('model_checkpoint_path: "checkpoint_200.ckpt"\n')
            resolved, step, st = train.resolve_resume_checkpoint(tmp)
            self.assertEqual(resolved, ckpt_200)
            self.assertEqual(step, 200)
            self.assertIsNone(st)

            # Prefer training_state.json when present and valid.
            train.save_training_state(tmp, {"step": 500, "checkpoint": ckpt_500})
            resolved, step, st = train.resolve_resume_checkpoint(tmp)
            self.assertEqual(resolved, ckpt_500)
            self.assertEqual(step, 500)
            assert st is not None
            self.assertEqual(st["step"], 500)

            # Explicit --resume-from overrides saved state.
            resolved, step, _ = train.resolve_resume_checkpoint(tmp, resume_from=ckpt_200)
            self.assertEqual(resolved, ckpt_200)
            self.assertEqual(step, 200)

            # Reject .meta suffix and missing checkpoint files.
            with self.assertRaises(ValueError):
                train.resolve_resume_checkpoint(tmp, resume_from=ckpt_200 + ".meta")
            with self.assertRaises(FileNotFoundError):
                train.resolve_resume_checkpoint(tmp, resume_from=os.path.join(ckpt_dir, "missing.ckpt"))

    def test_validate_resume_compatibility(self):
        args = types.SimpleNamespace(seq_length=10, layer_dim=128)
        train.validate_resume_compatibility(args, 95, {"seq_length": 10, "layer_dim": 128, "vocab_size": 95})
        with self.assertRaises(ValueError):
            train.validate_resume_compatibility(args, 95, {"seq_length": 11, "layer_dim": 128, "vocab_size": 95})
        with self.assertRaises(ValueError):
            train.validate_resume_compatibility(args, 95, {"seq_length": 10, "layer_dim": 64, "vocab_size": 95})
        with self.assertRaises(ValueError):
            train.validate_resume_compatibility(args, 96, {"seq_length": 10, "layer_dim": 128, "vocab_size": 95})

    def test_persistent_cache_roundtrip_without_source_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            cache_dir = os.path.join(out_dir, ".cache")
            data_path = os.path.join(tmp, "source.txt")
            with open(data_path, "w", encoding="utf-8") as f:
                for i in range(40):
                    f.write(f"pass{i:03d}\n")

            # Test both memory and disk modes persist resumable cache on disk.
            for storage in ("memory", "disk"):
                with utils.prepare_training_dataset(
                    path=data_path,
                    max_length=8,
                    storage=storage,
                    cache_dir=cache_dir,
                    jsd_sample_size=12,
                    keep_cache=True,
                    persistent_cache=True,
                ) as ds:
                    utils.save_charmaps(out_dir, ds.charmap, ds.inv_charmap)
                    expected_rows = ds.num_lines

                # Delete original source file to prove resume works purely from disk cache.
                if os.path.exists(data_path) and storage == "disk":
                    os.unlink(data_path)

                with utils.load_dataset_cache(cache_dir, charmap_dir=out_dir, max_length=8) as cached:
                    self.assertEqual(cached.num_lines, expected_rows)
                    self.assertEqual(cached.seq_length, 8)
                    self.assertEqual(len(cached.sample_lines), 12)
                    batch = next(cached.iter_batches(batch_size=8, rng=np.random.default_rng(0)))
                    self.assertEqual(batch.shape, (8, 8))
                    self.assertEqual(batch.dtype, np.int32)

            # Wrong seq_length fails fast.
            with self.assertRaises(ValueError):
                utils.load_dataset_cache(cache_dir, charmap_dir=out_dir, max_length=12)

            # Truncated mmap file fails fast.
            mmap_path = os.path.join(cache_dir, utils.CACHE_MMAP_NAME)
            with open(mmap_path, "ab") as f:
                f.write(b"\x00")
            with self.assertRaises(ValueError):
                utils.load_dataset_cache(cache_dir, charmap_dir=out_dir, max_length=8)

    def test_plot_load_state_continues_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            plot.reset(tmp)
            plot.plot("train disc cost", 1.0)
            plot.tick()
            plot.plot("train disc cost", 2.0)
            with mock.patch.object(plot, "_get_pyplot", return_value=None):
                plot.flush()

            restored = plot.load_state(tmp, start_iter=5)
            self.assertEqual(restored, 2)
            self.assertEqual(plot._iter[0], 5)
            plot.plot("train disc cost", 3.0)
            with mock.patch.object(plot, "_get_pyplot", return_value=None):
                plot.flush()
            self.assertEqual(plot._since_beginning["train disc cost"], {0: 1.0, 1: 2.0, 5: 3.0})

    def test_rng_state_restore_and_gradient_aggregator_start_step(self):
        rng1 = np.random.default_rng(42)
        _ = rng1.integers(0, 100, size=5)
        state = {"rng_state": rng1.bit_generator.state}
        rng2 = train._init_rng(seed=None, prev_state=state)
        np.testing.assert_array_equal(
            rng1.integers(0, 1000, size=5), rng2.integers(0, 1000, size=5)
        )

        agg = distributed.GradientAggregator(min_submissions=1, start_step=50)
        self.assertEqual(agg.step, 50)
        ready, info = agg.add("w1", 50, 4, 1.5, [("g", np.array([1.0], dtype=np.float32))])
        self.assertTrue(ready)
        assert info is not None
        self.assertEqual(info["step"], 50)
        self.assertEqual(agg.step, 51)

    def test_train_cli_resume_without_raw_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "run")
            cache_dir = os.path.join(out_dir, ".cache")
            data_path = os.path.join(tmp, "raw.txt")
            ckpt = os.path.join(out_dir, "checkpoints", "checkpoint_10.ckpt")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write("password1\npassword2\npassword3\n")
            _touch_fake_ckpt(ckpt)

            with utils.prepare_training_dataset(
                path=data_path,
                max_length=10,
                cache_dir=cache_dir,
                keep_cache=True,
                persistent_cache=True,
            ) as ds:
                utils.save_charmaps(out_dir, ds.charmap, ds.inv_charmap)
            train.save_training_state(
                out_dir,
                {"step": 10, "checkpoint": ckpt, "seq_length": 10, "layer_dim": 128, "vocab_size": len(ds.inv_charmap)},
            )
            os.unlink(data_path)

            # Resuming succeeds even though raw training file no longer exists!
            args = train.parse_args(
                ["-i", data_path, "-o", out_dir, "--resume", "--iters", "20"]
            )
            self.assertTrue(args.resume)

            with mock.patch("sys.stderr", new_callable=io.StringIO):
                # Reject conflicting flags.
                for bad in (
                    ["-i", data_path, "-o", out_dir, "--resume", "--resume-from", ckpt],
                    ["-i", data_path, "-o", out_dir, "--keep-cache", "--delete-cache"],
                    ["-i", data_path, "-o", out_dir, "--resume", "--rebuild-cache"],
                    ["-i", data_path, "-o", os.path.join(tmp, "nonexistent"), "--resume"],
                ):
                    with self.assertRaises(SystemExit, msg=f"Should reject {bad}"):
                        train.parse_args(bad)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed in this environment")
class TestResumeTensorFlowIntegration(unittest.TestCase):
    def test_end_to_end_train_and_resume_from_disk_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "train.txt")
            out_dir = os.path.join(tmp, "out")
            with open(data_path, "w", encoding="utf-8") as f:
                for i in range(32):
                    f.write(f"pw{i:04d}\n")

            args1 = train.parse_args(
                [
                    "-i", data_path,
                    "-o", out_dir,
                    "--device", "cpu",
                    "--batch-size", "4",
                    "--seq-length", "8",
                    "--layer-dim", "8",
                    "--critic-iters", "1",
                    "--save-every", "2",
                    "--iters", "3",
                ]
            )
            train.train(args1)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, train.TRAINING_STATE_NAME)))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, ".cache", utils.CACHE_MMAP_NAME)))
            os.unlink(data_path)

            # Resume without original training file up to iteration 5.
            args2 = train.parse_args(
                [
                    "-i", data_path,
                    "-o", out_dir,
                    "--resume",
                    "--device", "cpu",
                    "--batch-size", "4",
                    "--seq-length", "8",
                    "--layer-dim", "8",
                    "--critic-iters", "1",
                    "--save-every", "2",
                    "--iters", "5",
                ]
            )
            train.train(args2)
            state = train.load_training_state(out_dir)
            assert state is not None
            self.assertEqual(state["step"], 5)


if __name__ == "__main__":
    unittest.main()
