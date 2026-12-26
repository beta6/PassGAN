"""Automated edge-case, concurrency, CLI, and bug-hunting regression tests."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import compute  # noqa: E402
import console  # noqa: E402
from data import clean  # noqa: E402
import distributed  # noqa: E402
import sample  # noqa: E402
import utils  # noqa: E402


class _FakeSampleSession:
    """Deterministic stand-in for tf.Session returning sequential token rows."""

    def __init__(self, batch_size: int, seq_len: int, vocab_size: int):
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.calls = 0

    def run(self, _tensor):
        probs = np.zeros((self.batch_size, self.seq_len, self.vocab_size), dtype=np.float32)
        for row in range(self.batch_size):
            token = 2 + ((self.calls * self.batch_size + row) % (self.vocab_size - 2))
            probs[row, :-1, token] = 1.0
            probs[row, -1, 1] = 1.0  # padding token
        self.calls += 1
        return probs


class TestEdgeCasesAndConcurrency(unittest.TestCase):
    def test_sample_generate_with_session_exact_remainder_and_flushes(self):
        inv_charmap = ["unk", "`", "a", "b", "c", "d"]
        sess = _FakeSampleSession(batch_size=4, seq_len=5, vocab_size=len(inv_charmap))
        chunks = []
        written = sample.generate_with_session(
            session=sess,
            fake_inputs=object(),
            inv_charmap=inv_charmap,
            num_samples=13,
            batch_size=4,
            flush_every=2,
            on_chunk=chunks.append,
            log_label="mem://out",
        )
        self.assertEqual(written, 13)
        self.assertEqual([len(c) for c in chunks], [8, 5])
        self.assertEqual(sess.calls, 4)
        self.assertEqual(sum(chunks, [])[0], "aaaa")

    def test_prepare_dataset_uint16_and_invalid_utf8_and_internal_pad(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "wide.txt")
            with open(data_path, "wb") as f:
                # >256 unique Unicode characters forces uint16 encoding path.
                for cp in range(0x0100, 0x0220):
                    f.write(f"{chr(cp)}\n".encode("utf-8"))
                # Invalid UTF-8 byte becomes replacement char U+FFFD.
                f.write(b"a\xffb\n")
                # Password containing literal PAD_CHAR (`).
                f.write(b"x`y\n")

            with utils.prepare_training_dataset(
                path=data_path,
                max_length=5,
                max_vocab_size=2048,
                storage="memory",
                jsd_sample_size=20,
            ) as ds:
                self.assertGreater(len(ds.inv_charmap), 256)
                self.assertEqual(ds.dtype, np.dtype(np.uint16))
                # Verify invalid UTF-8 row decoded with replacement char in charmap.
                self.assertIn("\ufffd", ds.charmap)
                # Verify internal backtick row round-trips in raw decode (strip_padding=False).
                decoded_raw = utils.decode_samples(ds.data[-1:], ds.inv_charmap, strip_padding=False)
                self.assertEqual(decoded_raw[0][:3], ("x", "`", "y"))

    def test_shard_queue_concurrent_stress(self):
        q = distributed.ShardQueue(total_samples=505, shard_size=3, lease_seconds=60.0)
        seen = set()
        seen_lock = threading.Lock()
        errors = []

        def worker(wid: int):
            try:
                while True:
                    shard = q.acquire(f"w{wid}")
                    if shard is None:
                        break
                    with seen_lock:
                        self.assertNotIn(shard.shard_id, seen)
                        seen.add(shard.shard_id)
                    self.assertTrue(q.complete(shard.shard_id, shard.num_samples))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        self.assertEqual(errors, [])
        self.assertTrue(q.is_done)
        self.assertEqual(q.status()["completed_samples"], 505)
        self.assertEqual(len(seen), q.status()["total_shards"])

    def test_sampling_coordinator_rejects_oversized_and_bad_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "out.txt")
            with distributed.SamplingCoordinatorServer(
                output_path=out_path,
                total_samples=4,
                seq_length=6,
                layer_dim=8,
                batch_size=2,
                shard_size=4,
                host="127.0.0.1",
                port=0,
                max_payload_bytes=32,
            ) as coord:
                st, _h, _b = distributed._http_request(
                    coord.url, "POST", "/result?shard_id=0", body=b"x" * 128
                )
                self.assertEqual(st, 413)

                st_bad_id, _h, _b = distributed._http_request(
                    coord.url, "POST", "/result?shard_id=abc", body=b"hello"
                )
                self.assertEqual(st_bad_id, 400)

                st_bad_utf8, _h, _b = distributed._http_request(
                    coord.url, "POST", "/result?shard_id=0", body=b"\xff\xfe"
                )
                self.assertEqual(st_bad_utf8, 400)

                st_404, _h, _b = distributed._http_request(coord.url, "GET", "/does-not-exist")
                self.assertEqual(st_404, 404)

    def test_training_coordinator_weight_caching_and_bad_grads(self):
        weights = [("Generator.Input.W:0", np.array([1.0, 2.0], dtype=np.float32))]

        with distributed.TrainingCoordinatorServer(
            config={"seq_length": 4, "layer_dim": 8, "vocab_size": 5, "batch_size": 2, "critic_iters": 1},
            batch_provider=lambda c, b: np.zeros((c, b, 4), dtype=np.int32),
            get_weights=lambda: weights,
            apply_step=lambda _info: None,
            total_iters=2,
            min_workers=1,
            host="127.0.0.1",
            port=0,
        ) as coord:
            client = distributed.TrainingWorkerClient(coord.url, worker_id="w1")
            meta1, _b1, w1 = client.fetch_task()
            self.assertTrue(meta1["include_weights"])
            self.assertIsNotNone(w1)

            # Second fetch with same model_version must omit weights (bandwidth optimization).
            meta2, _b2, w2 = client.fetch_task()
            self.assertFalse(meta2["include_weights"])
            self.assertIsNone(w2)

            # Malformed binary gradient payload returns 400.
            st_malformed, _h, _b = distributed._http_request(
                coord.url,
                "POST",
                "/train/grads?worker_id=w1&step=0&sample_count=2&disc_cost=1.0",
                body=b"not-a-valid-frame",
                content_type="application/octet-stream",
            )
            self.assertEqual(st_malformed, 400)

            # Non-finite gradient payload returns 400.
            bad_frame = distributed.pack_arrays(
                [("gen:Generator.Input.W:0", np.array([np.nan, 0.0], dtype=np.float32))],
                require_finite=False,
            )
            st_nan, _h, _b = distributed._http_request(
                coord.url,
                "POST",
                "/train/grads?worker_id=w1&step=0&sample_count=2&disc_cost=1.0",
                body=bad_frame,
                content_type="application/octet-stream",
            )
            self.assertEqual(st_nan, 400)

            # Valid gradient advances step and bumps model_version.
            st_ok, resp = client.submit_grads(
                0, 2, 1.0, [("gen:Generator.Input.W:0", np.array([0.5, 0.5], dtype=np.float32))]
            )
            self.assertEqual(st_ok, 200)
            self.assertEqual(resp["model_version"], 2)

            # Next fetch sees updated version and receives new weights.
            meta3, _b3, w3 = client.fetch_task()
            self.assertTrue(meta3["include_weights"])
            self.assertIsNotNone(w3)

    def test_console_logger_thread_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, "threaded.log")
            logger = console.ConsoleLogger(log_file=log_path, no_color=True, stream=open(os.devnull, "w"))
            errors = []

            def writer(tid: int):
                try:
                    for i in range(50):
                        logger.info(f"msg-{tid}-{i}", component=f"t{tid}")
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=writer, args=(t,)) for t in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            logger.close()
            logger._explicit_stream.close()  # type: ignore[union-attr]

            self.assertEqual(errors, [])
            with open(log_path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
            self.assertEqual(len(lines), 400)
            self.assertTrue(all("\x1b[" not in ln for ln in lines))

    def test_clean_symlink_same_file_and_empty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "raw.txt")
            link = os.path.join(tmp, "raw_link.txt")
            dst = os.path.join(tmp, "empty_out.txt")
            with open(src, "wb") as f:
                f.write(b"\n\x07\x08\n")
            os.symlink(src, link)
            with self.assertRaises(ValueError):
                clean.clean_file(src, link)
            kept, skipped = clean.clean_file(src, dst, max_length=10)
            self.assertEqual((kept, skipped), (0, 2))

    def test_all_cli_help_exit_zero(self):
        commands = [
            [sys.executable, "sample.py", "--help"],
            [sys.executable, "train.py", "--help"],
            [sys.executable, "cluster.py", "worker", "--help"],
            [sys.executable, "data/clean.py", "--help"],
        ]
        for cmd in commands:
            res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=15)
            self.assertEqual(res.returncode, 0, msg=f"{cmd} failed: {res.stderr}")
            self.assertIn("--log-file", res.stdout)

    def test_sample_cli_accepts_all_pretrained_models(self):
        configs = [
            ("pretrained", "195000.ckpt", "10"),
            ("commonu11", "checkpoint_195000.ckpt", "11"),
            ("csho10", "checkpoint_150000.ckpt", "10"),
        ]
        for model_dir, ckpt_name, seq_len in configs:
            full_dir = os.path.join(REPO_ROOT, model_dir)
            ckpt = os.path.join(full_dir, "checkpoints", ckpt_name)
            if not os.path.isfile(ckpt + ".meta"):
                continue
            args = sample.parse_args(
                ["-i", full_dir, "-c", ckpt, "-l", seq_len, "--device", "gpu", "-n", "10"]
            )
            self.assertEqual(args.seq_length, int(seq_len))

    def test_compute_zero_gpus_and_memory_estimate_zero(self):
        self.assertEqual(compute.estimate_batch_memory_bytes(0, 10, 128, 95), 0)
        with mock.patch("os.cpu_count", return_value=None):
            hw = compute.detect_hardware(gpu_detector=lambda: ())
            self.assertEqual(hw.cpu_count, 1)

    def test_sampling_coordinator_preserves_empty_lines_with_split_nl(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "empty_lines.txt")
            with distributed.SamplingCoordinatorServer(
                output_path=out_path,
                total_samples=2,
                seq_length=4,
                layer_dim=8,
                batch_size=2,
                shard_size=2,
                host="127.0.0.1",
                port=0,
            ) as coord:
                client = distributed.SamplingWorkerClient(coord.url, worker_id="w-empty")
                _done, task = client.fetch_task()
                assert task is not None
                resp = client.submit_result(task["shard_id"], ["", ""])
                self.assertTrue(resp["accepted"])
                self.assertTrue(resp["done"])
                self.assertEqual(coord.queue.status()["completed_samples"], 2)

            with open(out_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "\n\n")


if __name__ == "__main__":
    unittest.main()
