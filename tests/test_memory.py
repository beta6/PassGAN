"""Unit tests for low-RAM dataset encoding, disk-backed memmap streaming, and lean N-gram LMs."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import train  # noqa: E402
import utils  # noqa: E402


class TestLowRamOptimizations(unittest.TestCase):
    def test_ngram_does_not_retain_raw_samples(self):
        lm = utils.NgramLanguageModel(2, ["abcd", "bcde", "abcd"])
        self.assertFalse(hasattr(lm, "_samples"))
        self.assertEqual(lm.total_ngrams, 9)
        self.assertEqual(len(list(lm.ngrams())), 9)
        self.assertAlmostEqual(lm.kl_to(lm), 0.0, places=6)

    def test_dtype_and_storage_mode_selection(self):
        self.assertEqual(utils._choose_encoded_dtype(95), np.dtype(np.uint8))
        self.assertEqual(utils._choose_encoded_dtype(256), np.dtype(np.uint8))
        self.assertEqual(utils._choose_encoded_dtype(257), np.dtype(np.uint16))
        self.assertEqual(utils._choose_encoded_dtype(70000), np.dtype(np.int32))

        self.assertEqual(utils._resolve_storage_mode("memory", 10**12), "memory")
        self.assertEqual(utils._resolve_storage_mode("disk", 10), "disk")
        self.assertEqual(
            utils._resolve_storage_mode("auto", 10 * 1024**2, max_dataset_ram_mb=50), "memory"
        )
        self.assertEqual(
            utils._resolve_storage_mode("auto", 100 * 1024**2, max_dataset_ram_mb=50), "disk"
        )
        self.assertEqual(
            utils._resolve_storage_mode("auto", 300 * 1024**2, available_ram_bytes=1024**3),
            "disk",
        )
        with self.assertRaises(ValueError):
            utils._resolve_storage_mode("invalid", 100)

    def test_prepare_dataset_memory_and_disk_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "big.txt")
            cache_dir = os.path.join(tmp, "cache")
            with open(data_path, "wb") as f:
                for i in range(100):
                    f.write(f"pw{i:04d}\r\n".encode("ascii"))
                f.write(b"\n")
                f.write(b"waytoolongpassword\n")
                f.write("café\n".encode("utf-8"))

            for storage in ("memory", "disk"):
                with utils.prepare_training_dataset(
                    path=data_path,
                    max_length=8,
                    storage=storage,
                    cache_dir=cache_dir,
                    jsd_sample_size=25,
                    write_chunk_rows=17,
                    seed=7,
                    keep_cache=False,
                ) as ds:
                    self.assertEqual(ds.storage, storage)
                    self.assertEqual(ds.dtype, np.dtype(np.uint8))
                    self.assertEqual(ds.num_lines, 101)
                    self.assertEqual(ds.seq_length, 8)
                    self.assertEqual(len(ds.sample_lines), 25)
                    self.assertTrue(all(len(s) == 8 for s in ds.sample_lines))

                    if storage == "disk":
                        self.assertIsNotNone(ds.cache_path)
                        self.assertTrue(os.path.isfile(ds.cache_path or ""))
                        self.assertEqual(ds.estimated_ram_bytes, 0)
                    else:
                        self.assertEqual(ds.estimated_ram_bytes, 101 * 8)

                    gen = ds.iter_batches(
                        batch_size=10, rng=np.random.default_rng(1), chunk_size=33
                    )
                    for _ in range(15):
                        batch = next(gen)
                        self.assertEqual(batch.shape, (10, 8))
                        self.assertEqual(batch.dtype, np.int32)
                        self.assertTrue(np.all((batch >= 0) & (batch < len(ds.inv_charmap))))

                    cache_path = ds.cache_path

                if storage == "disk":
                    assert cache_path is not None
                    self.assertFalse(os.path.exists(cache_path))

    def test_keep_cache_and_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "small.txt")
            cache_dir = os.path.join(tmp, "cache")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write("alpha\nbeta\ngamma\n")

            with utils.prepare_training_dataset(
                path=data_path,
                max_length=6,
                storage="disk",
                cache_dir=cache_dir,
                keep_cache=True,
                jsd_sample_size=0,
            ) as ds:
                kept_path = ds.cache_path
                self.assertEqual(ds.sample_lines, [])
                with self.assertRaises(ValueError):
                    next(ds.iter_batches(batch_size=10))
            assert kept_path is not None
            self.assertTrue(os.path.isfile(kept_path))

            with self.assertRaises(FileNotFoundError):
                utils.prepare_training_dataset(os.path.join(tmp, "missing.txt"), max_length=6)
            with self.assertRaises(ValueError):
                utils.prepare_training_dataset(data_path, max_length=0)
            with self.assertRaises(ValueError):
                utils.prepare_training_dataset(data_path, max_length=6, storage="bad")

    def test_train_cli_memory_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "train.txt")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write("password\n")
            args = train.parse_args(
                [
                    "-i",
                    data_path,
                    "-o",
                    os.path.join(tmp, "out"),
                    "--storage",
                    "disk",
                    "--cache-dir",
                    os.path.join(tmp, "cache"),
                    "--max-dataset-ram-mb",
                    "256",
                    "--chunk-size",
                    "4096",
                    "--jsd-sample-size",
                    "50000",
                    "--keep-cache",
                ]
            )
            self.assertEqual(args.storage, "disk")
            self.assertEqual(args.chunk_size, 4096)
            self.assertEqual(args.jsd_sample_size, 50000)
            self.assertTrue(args.keep_cache)

            with mock.patch("sys.stderr", new_callable=io.StringIO):
                for bad in (
                    ["-i", data_path, "-o", os.path.join(tmp, "out"), "--chunk-size", "0"],
                    ["-i", data_path, "-o", os.path.join(tmp, "out"), "--jsd-sample-size", "-1"],
                    ["-i", data_path, "-o", os.path.join(tmp, "out"), "--max-dataset-ram-mb", "0"],
                ):
                    with self.assertRaises(SystemExit, msg=f"Should reject {bad}"):
                        train.parse_args(bad)


if __name__ == "__main__":
    unittest.main()
