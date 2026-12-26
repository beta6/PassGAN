"""Unit tests for console.py (ANSI coloring, plain-text logfile output, ProgressReporter)."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cluster  # noqa: E402
import console  # noqa: E402
from data import clean  # noqa: E402
import sample  # noqa: E402
import train  # noqa: E402


class TestConsoleLogger(unittest.TestCase):
    def tearDown(self):
        console.close_logger()

    def test_strip_ansi_and_format_duration(self):
        colored = "\x1b[1m\x1b[32m[OK]\x1b[0m done"
        self.assertEqual(console.strip_ansi(colored), "[OK] done")
        self.assertEqual(console.format_duration(2.34), "2.3s")
        self.assertEqual(console.format_duration(45), "45s")
        self.assertEqual(console.format_duration(125), "2m 05s")
        self.assertEqual(console.format_duration(3665), "1h 01m 05s")

    def test_logfile_is_plain_text_and_respects_verbose(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, "logs", "run.log")
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"FORCE_COLOR": "1"}, clear=False):
                logger = console.ConsoleLogger(
                    log_file=log_path, no_color=False, verbose=False, stream=buf
                )
                try:
                    logger.task("Starting step", component="test")
                    logger.debug("Hidden debug message", component="test")
                    logger.ok("Completed step", component="test")
                    logger.warn("Watch out", component="test")
                    logger.banner("Test Banner", "subtitle")
                finally:
                    logger.close()

            console_out = buf.getvalue()
            self.assertIn("\x1b[", console_out)
            self.assertNotIn("Hidden debug message", console_out)

            with open(log_path, "r", encoding="utf-8") as f:
                file_out = f.read()
            self.assertNotIn("\x1b[", file_out)
            self.assertIn("[TASK ] [test] Starting step", file_out)
            self.assertIn("[OK   ] [test] Completed step", file_out)
            self.assertIn("[WARN ] [test] Watch out", file_out)
            self.assertNotIn("Hidden debug message", file_out)

            # Log path pointing to a directory must be rejected.
            with self.assertRaises(ValueError):
                console.ConsoleLogger(log_file=tmp)

    def test_no_color_env_disables_ansi(self):
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False):
            logger = console.ConsoleLogger(stream=buf)
            logger.info("plain message")
        self.assertNotIn("\x1b[", buf.getvalue())

    def test_progress_reporter_rate_limit_and_eta(self):
        buf = io.StringIO()
        logger = console.ConsoleLogger(no_color=True, stream=buf)
        reporter = console.ProgressReporter(
            label="Sampling",
            total=100,
            unit="pw",
            interval_seconds=60.0,
            component="sample",
            logger=logger,
        )
        self.assertTrue(reporter.maybe_report(25, extra="batch 1/4"))
        self.assertFalse(reporter.maybe_report(50, extra="batch 2/4"))
        self.assertTrue(reporter.maybe_report(100, extra="done", force=True))
        out = buf.getvalue()
        self.assertIn("25/100 (25.0%)", out)
        self.assertIn("ETA", out)
        self.assertIn("100/100 (100.0%)", out)

    def test_cli_log_flags_wired(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "train.txt")
            out_path = os.path.join(tmp, "clean.txt")
            log_path = os.path.join(tmp, "passgan.log")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write("password\n")

            t_args = train.parse_args(
                ["-i", data_path, "-o", os.path.join(tmp, "out"), "--log-file", log_path, "--no-color", "--verbose"]
            )
            self.assertEqual(t_args.log_file, log_path)
            self.assertTrue(t_args.no_color)
            self.assertTrue(t_args.verbose)

            c_args = clean.parse_args([data_path, out_path, "--log-file", log_path, "--no-color"])
            self.assertEqual(c_args.log_file, log_path)

            w_args = cluster.parse_args(
                ["worker", "--task", "train", "--coordinator", "http://127.0.0.1:8765", "--log-file", log_path]
            )
            self.assertEqual(w_args.log_file, log_path)

            pretrained_dir = os.path.join(REPO_ROOT, "pretrained")
            ckpt = os.path.join(pretrained_dir, "checkpoints", "195000.ckpt")
            if os.path.isfile(ckpt + ".meta"):
                s_args = sample.parse_args(
                    ["-i", pretrained_dir, "-c", ckpt, "--log-file", log_path, "--no-color", "--verbose"]
                )
                self.assertEqual(s_args.log_file, log_path)


if __name__ == "__main__":
    unittest.main()
