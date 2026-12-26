"""Unit tests for modernized PassGAN modules, defensive checks, and optional TF ops."""

from __future__ import annotations

import importlib.util
import io
import os
import pickle
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data import clean  # noqa: E402
import models  # noqa: E402
import sample  # noqa: E402
import tflib as lib  # noqa: E402
import tflib.ops.conv1d as conv1d  # noqa: E402
import tflib.ops.linear as linear  # noqa: E402
import tflib.plot as plot  # noqa: E402
import train  # noqa: E402
import utils  # noqa: E402

HAS_TF = importlib.util.find_spec("tensorflow") is not None


class _FakeVar:
    """Minimal hashable stand-in for a TF Variable used to test tflib registry."""

    def __init__(self, initial_value, name=None):
        self.initial_value = initial_value
        self.name = name


class TestUtils(unittest.TestCase):
    def test_tokenize_string(self):
        self.assertEqual(utils.tokenize_string("Hello World"), ("hello", "world"))

    def test_ngram_invalid_n(self):
        with self.assertRaises(ValueError):
            utils.NgramLanguageModel(0, ["abc"])

    def test_ngram_empty_model_defensive(self):
        empty = utils.NgramLanguageModel(2, ["a"])  # shorter than n=2
        non_empty = utils.NgramLanguageModel(2, ["ab", "bc"])

        self.assertEqual(empty.total_ngrams, 0)
        self.assertEqual(empty.log_likelihood(("a", "b")), -np.inf)
        self.assertEqual(empty.cosine_sim_with(non_empty), 0.0)
        self.assertEqual(empty.precision_wrt(non_empty), 0.0)
        self.assertEqual(empty.recall_wrt(non_empty), 0.0)
        self.assertEqual(empty.js_with(empty), 0.0)
        self.assertEqual(empty.js_with(non_empty), 1.0)
        self.assertEqual(non_empty.js_with(empty), 1.0)
        with self.assertRaises(ValueError):
            non_empty.kl_to(empty)

    def test_ngram_metrics_identical_and_disjoint(self):
        m1 = utils.NgramLanguageModel(1, ["abc", "def"])
        m2 = utils.NgramLanguageModel(1, ["abc", "def"])
        m3 = utils.NgramLanguageModel(1, ["xyz"])

        self.assertAlmostEqual(m1.js_with(m2), 0.0, places=6)
        self.assertAlmostEqual(m1.cosine_sim_with(m2), 1.0, places=6)
        self.assertAlmostEqual(m1.precision_wrt(m2), 1.0, places=6)
        self.assertAlmostEqual(m1.recall_wrt(m2), 1.0, places=6)
        self.assertAlmostEqual(m1.kl_to(m2), 0.0, places=6)

        self.assertAlmostEqual(m1.js_with(m3), 1.0, places=6)
        self.assertAlmostEqual(m1.cosine_sim_with(m3), 0.0, places=6)
        self.assertAlmostEqual(m1.precision_wrt(m3), 0.0, places=6)

    def test_ngram_tokenize_option(self):
        m = utils.NgramLanguageModel(1, ["Foo Bar"], tokenize=True)
        self.assertEqual(m.unique_ngrams(), {("foo",), ("bar",)})

    def test_load_dataset_streams_filters_and_pads(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "pw.txt")
            temp_out = os.path.join(tmp, "sub", "tempshf.txt")
            with open(data_path, "wb") as f:
                f.write(b"pass\r\n")
                f.write(b"\n")
                f.write(b"toolongpassword\n")
                f.write(b"ab\n")
                f.write(b"bad\xffbyte\n")

            buf = io.StringIO()
            with redirect_stdout(buf):
                lines1, cm1, icm1 = utils.load_dataset(
                    data_path,
                    max_length=8,
                    max_vocab_size=20,
                    seed=42,
                    temp_output_path=temp_out,
                )
            with redirect_stdout(io.StringIO()):
                lines2, cm2, icm2 = utils.load_dataset(
                    data_path,
                    max_length=8,
                    max_vocab_size=20,
                    seed=42,
                )

            self.assertEqual(len(lines1), 3)
            self.assertTrue(all(len(line) == 8 for line in lines1))
            self.assertIn("pass````", lines1)
            self.assertIn("ab``````", lines1)
            self.assertEqual(lines1, lines2)
            self.assertEqual(cm1, cm2)
            self.assertEqual(icm1, icm2)
            self.assertEqual(cm1["unk"], 0)
            self.assertTrue(os.path.isfile(temp_out))

    def test_load_dataset_vocab_cap_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_path = os.path.join(tmp, "empty.txt")
            with open(empty_path, "w", encoding="utf-8") as f:
                f.write("\n\n123456789012345\n")

            small_path = os.path.join(tmp, "small.txt")
            with open(small_path, "w", encoding="utf-8") as f:
                f.write("abcdef\nghijkl\n")

            with self.assertRaises(FileNotFoundError):
                utils.load_dataset(os.path.join(tmp, "missing.txt"), max_length=10)
            with self.assertRaises(ValueError):
                utils.load_dataset(small_path, max_length=0)
            with self.assertRaises(ValueError):
                utils.load_dataset(small_path, max_length=10, max_vocab_size=1)
            with self.assertRaises(ValueError):
                utils.load_dataset(empty_path, max_length=5)

            with redirect_stdout(io.StringIO()):
                _lines, cm, icm = utils.load_dataset(
                    small_path, max_length=6, max_vocab_size=4
                )
            self.assertEqual(len(cm), 4)
            self.assertEqual(len(icm), 4)

    def test_save_and_load_charmaps_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cm = {"unk": 0, "`": 1, "a": 2}
            icm = ["unk", "`", "a"]
            utils.save_charmaps(tmp, cm, icm)
            loaded_cm, loaded_icm = utils.load_charmaps(tmp)
            self.assertEqual(loaded_cm, cm)
            self.assertEqual(loaded_icm, icm)

            # Corrupt mismatch
            with open(os.path.join(tmp, "inv_charmap.pickle"), "wb") as f:
                pickle.dump(["unk", "a", "`"], f)
            with self.assertRaises(ValueError):
                utils.load_charmaps(tmp)

            # Length mismatch
            with open(os.path.join(tmp, "inv_charmap.pickle"), "wb") as f:
                pickle.dump(["unk", "`"], f)
            with self.assertRaises(ValueError):
                utils.load_charmaps(tmp)

    def test_load_real_pretrained_charmaps(self):
        for model_dir in ("pretrained", "commonu11", "csho10"):
            full_dir = os.path.join(REPO_ROOT, model_dir)
            if not os.path.isdir(full_dir):
                continue
            cm, icm = utils.load_charmaps(full_dir)
            self.assertGreater(len(cm), 10)
            self.assertEqual(len(cm), len(icm))
            self.assertEqual(cm.get("unk"), 0)

    def test_decode_samples(self):
        icm = ["unk", "`", "a", "b"]
        arr = np.array([[2, 3, 1, 1], [3, 1, 2, 1]])
        self.assertEqual(
            utils.decode_samples(arr, icm, strip_padding=False),
            [("a", "b", "`", "`"), ("b", "`", "a", "`")],
        )
        self.assertEqual(
            utils.decode_samples(arr, icm, strip_padding=True),
            ["ab", "b`a"],
        )
        with self.assertRaises(ValueError):
            utils.decode_samples([[99]], icm)
        with self.assertRaises(ValueError):
            utils.decode_samples([[0]], [])


class TestCleanScript(unittest.TestCase):
    def test_filter_ascii(self):
        self.assertEqual(clean.filter_ascii(b"abc\xff\x80123"), "abc123")
        with self.assertRaises(TypeError):
            clean.filter_ascii("not bytes")  # type: ignore[arg-type]

    def test_clean_file_filters_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "raw.txt")
            dst = os.path.join(tmp, "cleaned.txt")
            dst_sp = os.path.join(tmp, "cleaned_spaces.txt")
            with open(src, "wb") as f:
                f.write(b"valid1\r\n")
                f.write(b"has space\n")
                f.write(b"\n")
                f.write(b"12345678901\n")  # len 11
                f.write(b"ctrl\x07char\n")
                f.write(b"cafe\xc3\xa9\n")  # non-ascii stripped -> "cafe"

            kept, skipped = clean.clean_file(src, dst, max_length=10, allow_spaces=False)
            self.assertEqual((kept, skipped), (2, 4))
            with open(dst, "r", encoding="ascii") as f:
                self.assertEqual(f.read().splitlines(), ["valid1", "cafe"])

            kept_sp, skipped_sp = clean.clean_file(
                src, dst_sp, max_length=10, allow_spaces=True
            )
            self.assertEqual((kept_sp, skipped_sp), (3, 3))

            with self.assertRaises(ValueError):
                clean.clean_file(src, src)
            with self.assertRaises(ValueError):
                clean.clean_file(src, dst, max_length=0)
            with self.assertRaises(FileNotFoundError):
                clean.clean_file(os.path.join(tmp, "nope.txt"), dst)

    def test_clean_parse_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "raw.txt")
            dst = os.path.join(tmp, "out.txt")
            with open(src, "w", encoding="ascii") as f:
                f.write("abc\n")
            args = clean.parse_args([src, dst, "--max-length", "12", "--allow-spaces"])
            self.assertEqual(args.max_length, 12)
            self.assertTrue(args.allow_spaces)

            with redirect_stdout(io.StringIO()), mock.patch(
                "sys.stderr", new_callable=io.StringIO
            ):
                with self.assertRaises(SystemExit):
                    clean.parse_args([src, src])
                with self.assertRaises(SystemExit):
                    clean.parse_args([src, dst, "--max-length", "0"])


class TestTflib(unittest.TestCase):
    def setUp(self):
        lib.delete_all_params()
        lib.delete_param_aliases()
        plot.reset()

    def tearDown(self):
        lib.delete_all_params()
        lib.delete_param_aliases()
        plot.reset()

    def test_param_registry_and_alias_cycle_detection(self):
        fake_tf = types.SimpleNamespace(Variable=_FakeVar)
        with mock.patch.object(lib, "_get_tf", return_value=fake_tf):
            p1 = lib.param("Generator.Input.W", np.zeros((2, 2), dtype=np.float32))
            p2 = lib.param("Generator.Input.W", np.ones((2, 2), dtype=np.float32))
            p3 = lib.param("Discriminator.Output.b", np.zeros((1,), dtype=np.float32))

            self.assertIs(p1, p2)
            self.assertEqual(lib.params_with_name("Generator"), [p1])
            self.assertEqual(lib.params_with_name("Discriminator"), [p3])

            lib.alias_params({p1: p3})
            self.assertIs(lib.param("Generator.Input.W"), p3)

            with self.assertRaises(ValueError):
                lib.alias_params({p1: p1})

            lib.alias_params({p3: p1})
            with self.assertRaises(ValueError):
                lib.param("Generator.Input.W")

            with self.assertRaises(ValueError):
                lib.param("")
            with self.assertRaises(TypeError):
                lib.params_with_name(123)  # type: ignore[arg-type]

    def test_print_model_settings(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            lib.print_model_settings({"BATCH_SIZE": 64, "lower": 1, "T": 2})
            lib.print_model_settings_dict({"b": 2, "a": 1})
        out = buf.getvalue()
        self.assertIn("BATCH_SIZE: 64", out)
        self.assertNotIn("lower", out)
        self.assertIn("a: 1", out)

    def test_plot_flush_writes_log_without_matplotlib(self):
        with tempfile.TemporaryDirectory() as tmp:
            plot.reset(tmp)
            plot.plot("train disc cost", 1.5)
            plot.tick()
            plot.plot("train disc cost", 2.5)
            with mock.patch.object(plot, "_get_pyplot", return_value=None):
                with redirect_stdout(io.StringIO()) as buf:
                    plot.flush()

            self.assertIn("2.0", buf.getvalue())
            log_path = os.path.join(tmp, "log.pkl")
            self.assertTrue(os.path.isfile(log_path))
            with open(log_path, "rb") as f:
                data = pickle.load(f)
            self.assertEqual(data["train disc cost"], {0: 1.5, 1: 2.5})

        with self.assertRaises(ValueError):
            plot.plot("", 1.0)

    def test_conv1d_mask_and_validation(self):
        mask_a = conv1d._build_mask(5, 4, 4, "a", 2)
        mask_b = conv1d._build_mask(5, 4, 4, "b", 2)
        self.assertEqual(mask_a.shape, (5, 4, 4))
        self.assertEqual(float(mask_a[3:, :, :].sum()), 0.0)
        self.assertEqual(float(mask_a[2, 0, 0]), 0.0)
        self.assertEqual(float(mask_b[2, 0, 0]), 1.0)
        self.assertEqual(float(mask_b[2, 1, 0]), 0.0)

        with self.assertRaises(ValueError):
            conv1d._validate_conv1d_args("", 4, 4, 3, 1, None)
        with self.assertRaises(ValueError):
            conv1d._validate_conv1d_args("c", 0, 4, 3, 1, None)
        with self.assertRaises(ValueError):
            conv1d._validate_conv1d_args("c", 4, 4, 3, 1, ("z", 2))

    def test_linear_init_weights_modes(self):
        for init in (
            None,
            "lecun",
            "glorot",
            "he",
            "glorot_he",
            "orthogonal",
            ("uniform", 0.5),
        ):
            w = linear._init_weights(6, 4, init, gain=1.0)
            self.assertEqual(w.shape, (6, 4))
            self.assertEqual(w.dtype, np.float32)

        linear.set_weights_stdev(0.01)
        try:
            w = linear._init_weights(8, 8, "glorot", gain=1.0)
            self.assertLess(np.max(np.abs(w)), 0.05)
        finally:
            linear.unset_weights_stdev()

        with self.assertRaises(ValueError):
            linear._init_weights(4, 4, "bogus", gain=1.0)
        with self.assertRaises(ValueError):
            linear._init_weights(4, 4, ("uniform", -1.0), gain=1.0)
        with self.assertRaises(ValueError):
            linear.set_weights_stdev(0.0)


class TestTrainAndSample(unittest.TestCase):
    def test_inf_train_gen_shapes_and_validation(self):
        lines = ["abc`", "def`", "gh!z", "ijk`"]
        cm = {"unk": 0, "`": 1, "a": 2, "b": 3, "c": 4, "d": 5, "e": 6, "f": 7}
        gen = train.inf_train_gen(lines, 2, cm, rng=np.random.default_rng(0))
        batch = next(gen)
        self.assertEqual(batch.shape, (2, 4))
        self.assertEqual(batch.dtype, np.int32)
        self.assertTrue(np.all((batch >= 0) & (batch < len(cm))))

        with self.assertRaises(ValueError):
            next(train.inf_train_gen(["abc"], 4, cm))
        with self.assertRaises(ValueError):
            next(train.inf_train_gen(lines, 0, cm))
        with self.assertRaises(ValueError):
            next(train.inf_train_gen(lines, 2, {}))

    def test_compute_validation_jsd_small_and_normal(self):
        with redirect_stdout(io.StringIO()) as buf:
            lms_small = train._compute_validation_jsd(["abcde", "fghij"], batch_size=2)
        self.assertEqual(len(lms_small), 4)
        self.assertIn("too small", buf.getvalue())

        lines = [f"pass{i:04d}``" for i in range(50)]
        with redirect_stdout(io.StringIO()) as buf:
            lms = train._compute_validation_jsd(lines, batch_size=4)
        self.assertEqual(len(lms), 4)
        self.assertIn("Validation baseline JSD for n=1", buf.getvalue())

    def test_train_parse_args_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "train.txt")
            out_dir = os.path.join(tmp, "out")
            existing_file = os.path.join(tmp, "file")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write("password\n")
            with open(existing_file, "w", encoding="utf-8") as f:
                f.write("x")

            args = train.parse_args(
                [
                    "--training-data",
                    data_path,
                    "--output-dir",
                    out_dir,
                    "--lambda",
                    "5.5",
                    "--learning-rate",
                    "0.0002",
                    "--seed",
                    "7",
                ]
            )
            self.assertAlmostEqual(args.lamb, 5.5)
            self.assertAlmostEqual(args.learning_rate, 0.0002)
            self.assertEqual(args.seed, 7)

            train.initdirs(args)
            self.assertTrue(os.path.isdir(os.path.join(out_dir, "checkpoints")))
            self.assertTrue(os.path.isdir(os.path.join(out_dir, "samples")))

            bad_invocations = [
                ["--training-data", os.path.join(tmp, "missing.txt"), "-o", out_dir],
                ["-i", data_path, "-o", existing_file],
                ["-i", data_path, "-o", out_dir, "--save-every", "0"],
                ["-i", data_path, "-o", out_dir, "--iters", "0"],
                ["-i", data_path, "-o", out_dir, "--batch-size", "0"],
                ["-i", data_path, "-o", out_dir, "--seq-length", "0"],
                ["-i", data_path, "-o", out_dir, "--layer-dim", "0"],
                ["-i", data_path, "-o", out_dir, "--critic-iters", "0"],
                ["-i", data_path, "-o", out_dir, "--lambda", "-1"],
                ["-i", data_path, "-o", out_dir, "--lambda", "nan"],
                ["-i", data_path, "-o", out_dir, "--learning-rate", "0"],
                ["-i", data_path, "-o", out_dir, "--max-vocab-size", "1"],
            ]
            with mock.patch("sys.stderr", new_callable=io.StringIO):
                for bad_args in bad_invocations:
                    with self.assertRaises(SystemExit, msg=f"Should reject {bad_args}"):
                        train.parse_args(bad_args)

    def test_sample_parse_args_and_getmaps(self):
        pretrained_dir = os.path.join(REPO_ROOT, "pretrained")
        ckpt = os.path.join(pretrained_dir, "checkpoints", "195000.ckpt")
        if os.path.isfile(ckpt + ".meta"):
            args = sample.parse_args(
                [
                    "--input-dir",
                    pretrained_dir,
                    "--checkpoint",
                    ckpt,
                    "--num-samples",
                    "10",
                    "--batch-size",
                    "4",
                    "--append",
                ]
            )
            self.assertTrue(args.append)
            cm, icm = sample.getmaps(args)
            self.assertEqual(len(cm), len(icm))

            with mock.patch("sys.stderr", new_callable=io.StringIO):
                for bad_args in [
                    ["-i", pretrained_dir, "-c", ckpt + ".meta"],
                    ["-i", pretrained_dir, "-c", ckpt, "-n", "0"],
                    ["-i", pretrained_dir, "-c", ckpt, "-b", "0"],
                    ["-i", pretrained_dir, "-c", ckpt, "-l", "0"],
                    ["-i", pretrained_dir, "-c", ckpt, "-d", "0"],
                    ["-i", pretrained_dir, "-c", ckpt, "--flush-every", "0"],
                    ["-i", pretrained_dir, "-c", ckpt, "-o", pretrained_dir],
                ]:
                    with self.assertRaises(SystemExit, msg=f"Should reject {bad_args}"):
                        sample.parse_args(bad_args)

    def test_sample_write_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.txt")
            with open(out, "w", encoding="utf-8") as f:
                sample._write_samples(f, ["alpha", "beta"])
            with open(out, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "alpha\nbeta\n")


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed in this environment")
class TestTensorFlowIntegration(unittest.TestCase):
    def setUp(self):
        import tensorflow.compat.v1 as tf

        tf.disable_v2_behavior()
        tf.reset_default_graph()
        lib.delete_all_params()
        lib.delete_param_aliases()

    def test_generator_discriminator_batch_size_one(self):
        import tensorflow.compat.v1 as tf

        gen = models.Generator(n_samples=1, seq_len=10, layer_dim=16, output_dim=12)
        disc = models.Discriminator(gen, seq_len=10, layer_dim=16, input_dim=12)
        self.assertEqual(gen.shape.as_list(), [1, 10, 12])
        self.assertEqual(disc.shape.as_list(), [1, 1])

        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            g_val, d_val = sess.run([gen, disc])
            self.assertTrue(np.all(np.isfinite(g_val)))
            self.assertTrue(np.all(np.isfinite(d_val)))
            self.assertTrue(np.allclose(g_val.sum(axis=2), 1.0, atol=1e-5))

    def test_linear_3d_and_conv1d_mask_weightnorm(self):
        import tensorflow.compat.v1 as tf

        x3 = tf.placeholder(tf.float32, shape=[2, 5, 4])
        y3 = linear.Linear("TestLin3D", 4, 3, x3, weightnorm=True)
        self.assertEqual(y3.shape.as_list(), [2, 5, 3])

        xc = tf.placeholder(tf.float32, shape=[2, 4, 6])
        yc = conv1d.Conv1D(
            "TestConv", 4, 4, 5, xc, mask_type=("a", 2), weightnorm=True
        )
        self.assertEqual(yc.shape.as_list(), [2, 4, 6])

        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            y3_val, yc_val = sess.run(
                [y3, yc],
                feed_dict={
                    x3: np.ones((2, 5, 4), dtype=np.float32),
                    xc: np.ones((2, 4, 6), dtype=np.float32),
                },
            )
            self.assertTrue(np.all(np.isfinite(y3_val)))
            self.assertTrue(np.all(np.isfinite(yc_val)))

    def test_restore_pretrained_checkpoints_and_exact_count(self):
        configs = [
            ("pretrained", "195000.ckpt", 10),
            ("commonu11", "checkpoint_195000.ckpt", 11),
            ("csho10", "checkpoint_150000.ckpt", 10),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for model_dir, ckpt_name, seq_len in configs:
                full_dir = os.path.join(REPO_ROOT, model_dir)
                ckpt = os.path.join(full_dir, "checkpoints", ckpt_name)
                if not os.path.isfile(ckpt + ".meta"):
                    continue
                out = os.path.join(tmp, f"{model_dir}.txt")
                args = sample.parse_args(
                    [
                        "-i",
                        full_dir,
                        "-c",
                        ckpt,
                        "-o",
                        out,
                        "-l",
                        str(seq_len),
                        "-n",
                        "5",
                        "-b",
                        "4",
                        "--seed",
                        "123",
                    ]
                )
                count = sample.generate(args)
                self.assertEqual(count, 5)
                with open(out, "r", encoding="utf-8") as f:
                    lines = f.read().splitlines()
                self.assertEqual(len(lines), 5)


if __name__ == "__main__":
    unittest.main()
