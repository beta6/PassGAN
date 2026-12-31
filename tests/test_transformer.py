"""Unit tests for the Keras 3 / TF 2.22+ byte-level decoder-only Transformer."""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import sys
import tempfile
import types
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import transformer_model as tm  # noqa: E402
import transformer_sample  # noqa: E402
import transformer_train  # noqa: E402

HAS_TF_KERAS = (
    importlib.util.find_spec("tensorflow") is not None
    and importlib.util.find_spec("keras") is not None
)


class _ToyCausalLM:
    """Exact probabilistic bigram-over-bytes table used to verify scoring/sampling/enum."""

    def __init__(self, tokenizer: tm.ByteTokenizer, allowed_bytes: list[int]):
        self.tok = tokenizer
        self.allowed = list(allowed_bytes)
        self.vocab = tokenizer.vocab_size
        # Assign deterministic, well-separated logits over allowed bytes + EOS.
        self.rng = np.random.default_rng(123)

    def __call__(self, seqs: np.ndarray) -> np.ndarray:
        bsz, seq_len = seqs.shape
        logits = np.full((bsz, seq_len, self.vocab), -1e9, dtype=np.float64)
        for b in range(bsz):
            for t in range(seq_len):
                prev = int(seqs[b, t])
                # Predict next token from prev (deterministic hash-like preference).
                for rank, ch in enumerate(self.allowed):
                    logits[b, t, ch] = 3.0 - 0.8 * rank + 0.15 * ((prev + rank) % 3)
                # EOS rises with sequence position so strings terminate naturally.
                logits[b, t, self.tok.eos_id] = 1.0 + 0.7 * t
        return logits


class TestTransformerConfigAndParams(unittest.TestCase):
    def test_presets_and_exact_param_count(self):
        for preset in ("tiny", "small", "medium", "large"):
            cfg = tm.TransformerConfig.from_preset(preset)
            tm.validate_transformer_config(cfg)
            n_params = tm.estimate_param_count(cfg)
            self.assertGreater(n_params, 0)

        small_params = tm.estimate_param_count(tm.TransformerConfig.from_preset("small"))
        med_params = tm.estimate_param_count(tm.TransformerConfig.from_preset("medium"))
        self.assertTrue(20_000_000 <= small_params <= 32_000_000, msg=f"small={small_params}")
        self.assertTrue(75_000_000 <= med_params <= 95_000_000, msg=f"medium={med_params}")

        # Exact manual check for tiny config.
        tiny = tm.TransformerConfig.from_preset("tiny")
        self.assertEqual(tiny.head_dim, 32)
        self.assertEqual(tiny.block_size, 33)
        self.assertEqual(tiny.full_seq_len, 34)
        d, ff, v, pos = 128, 512, 259, 33
        expected = (
            v * d
            + pos * d
            + 2 * (4 * d + 4 * (d * d + d) + (d * ff + ff) + (ff * d + d))
            + 2 * d
            + d * v
        )
        self.assertEqual(tm.estimate_param_count(tiny), expected)

    def test_config_json_roundtrip_and_validation(self):
        cfg = tm.TransformerConfig.from_preset("tiny", dropout=0.1, activation="silu")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cfg.json")
            cfg.save_json(path)
            loaded = tm.TransformerConfig.load_json(path)
            self.assertEqual(loaded, cfg)

        bad_cases = [
            dict(vocab_size=3),
            dict(max_password_bytes=0),
            dict(n_layers=0),
            dict(d_model=127, n_heads=4),
            dict(ff_dim=0),
            dict(dropout=1.0),
            dict(dropout=-0.1),
            dict(dropout=float("nan")),
            dict(activation="tanh"),
            dict(pad_id=256, bos_id=256, eos_id=258),
            dict(eos_id=999),
        ]
        for kwargs in bad_cases:
            base = tm.TransformerConfig.from_preset("tiny").to_dict()
            base.update(kwargs)
            with self.assertRaises(ValueError, msg=f"Should reject {kwargs}"):
                tm.TransformerConfig.from_dict(base)

    def test_warmup_cosine_lr_curve(self):
        self.assertAlmostEqual(
            tm.compute_warmup_cosine_lr(0, 1e-3, warmup_steps=10, total_steps=110), 1e-4
        )
        self.assertAlmostEqual(
            tm.compute_warmup_cosine_lr(9, 1e-3, warmup_steps=10, total_steps=110), 1e-3
        )
        # Cosine midpoint is halfway between peak (1e-3) and floor (1e-4).
        self.assertAlmostEqual(
            tm.compute_warmup_cosine_lr(60, 1e-3, warmup_steps=10, total_steps=110, min_lr_ratio=0.1),
            0.55e-3,
        )
        self.assertAlmostEqual(
            tm.compute_warmup_cosine_lr(110, 1e-3, warmup_steps=10, total_steps=110, min_lr_ratio=0.1),
            1e-4,
        )
        self.assertAlmostEqual(
            tm.compute_warmup_cosine_lr(500, 1e-3, warmup_steps=10, total_steps=110, min_lr_ratio=0.1),
            1e-4,
        )
        with self.assertRaises(ValueError):
            tm.compute_warmup_cosine_lr(0, 0.0, 10, 100)
        with self.assertRaises(ValueError):
            tm.compute_warmup_cosine_lr(0, 1e-3, -1, 100)
        with self.assertRaises(ValueError):
            tm.compute_warmup_cosine_lr(0, 1e-3, 10, 100, min_lr_ratio=1.5)


class TestByteTokenizerAndStreaming(unittest.TestCase):
    def test_encode_decode_roundtrip_and_unicode(self):
        tok = tm.ByteTokenizer(max_password_bytes=16)
        samples = ["password", "p@ss word!", "café", "日本語", "a"]
        for s in samples:
            enc = tok.encode_password(s)
            self.assertIsNotNone(enc)
            assert enc is not None
            self.assertEqual(enc[0], tok.bos_id)
            self.assertEqual(enc[-1], tok.eos_id)
            self.assertEqual(tok.decode_tokens(enc), s)

        # Too long returns None unless truncate=True.
        self.assertIsNone(tok.encode_password("x" * 17))
        trunc = tok.encode_password("x" * 17, truncate=True)
        assert trunc is not None
        self.assertEqual(len(trunc), tok.full_seq_len)
        self.assertEqual(tok.decode_tokens(trunc), "x" * 16)

        # Invalid UTF-8 byte sequence skipped in strict mode, replaced otherwise.
        self.assertIsNone(tok.decode_tokens([tok.bos_id, 0xFF, 0xFE, tok.eos_id], strict_utf8=True))
        self.assertIsNotNone(tok.decode_tokens([tok.bos_id, 0xFF, 0xFE, tok.eos_id], strict_utf8=False))

    def test_encode_batch_shift_and_pad_mask(self):
        tok = tm.ByteTokenizer(max_password_bytes=4)
        x, y, w = tok.encode_batch(["ab", "abcd"])
        self.assertEqual(x.shape, (2, 5))
        self.assertEqual(y.shape, (2, 5))
        self.assertEqual(w.shape, (2, 5))

        # "ab" -> full=[BOS, 'a', 'b', EOS], shifted x=[BOS, 'a', 'b', PAD, PAD], y=['a', 'b', EOS, PAD, PAD]
        np.testing.assert_array_equal(x[0], [tok.bos_id, ord("a"), ord("b"), tok.pad_id, tok.pad_id])
        np.testing.assert_array_equal(y[0], [ord("a"), ord("b"), tok.eos_id, tok.pad_id, tok.pad_id])
        np.testing.assert_array_equal(w[0], [1.0, 1.0, 1.0, 0.0, 0.0])

        # Full-length "abcd" fills all 5 shifted positions with zero wasted pad.
        np.testing.assert_array_equal(x[1], [tok.bos_id, ord("a"), ord("b"), ord("c"), ord("d")])
        np.testing.assert_array_equal(y[1], [ord("a"), ord("b"), ord("c"), ord("d"), tok.eos_id])
        np.testing.assert_array_equal(w[1], [1.0, 1.0, 1.0, 1.0, 1.0])

    def test_streaming_batches_shuffle_and_empty_file_guard(self):
        tok = tm.ByteTokenizer(max_password_bytes=8)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "pre.txt")
            p2 = os.path.join(tmp, "real.txt")
            empty = os.path.join(tmp, "empty.txt")
            with open(p1, "w", encoding="utf-8") as f:
                f.write("one\ntwo\n\nwaytoolongpassword\n")
            with open(p2, "w", encoding="utf-8") as f:
                f.write("three\nfour\nfive\n")
            with open(empty, "w", encoding="utf-8") as f:
                f.write("\nwaytoolongpassword\n")

            batches = list(
                tm.iter_password_batches(
                    [p1, p2], tok, batch_size=2, shuffle_buffer=4, seed=42, drop_remainder=False
                )
            )
            self.assertEqual(len(batches), 3)  # 5 valid lines -> 2, 2, 1
            self.assertEqual(sum(b[0].shape[0] for b in batches), 5)

            # Empty/all-skipped input terminates cleanly even with repeat=True.
            self.assertEqual(
                list(tm.iter_password_batches([empty], tok, batch_size=2, repeat=True)),
                [],
            )


class TestSamplingScoringAndEnumeration(unittest.TestCase):
    def test_exact_probability_sum_to_one(self):
        tok = tm.ByteTokenizer(max_password_bytes=2)
        allowed = [ord("a"), ord("b")]
        lm = _ToyCausalLM(tok, allowed)

        # Enumerate ALL strings of length 0..2 over {'a', 'b'} and verify probabilities sum to 1.
        # Note: length-2 strings may also continue past max_password_bytes in unbounded LM;
        # score_passwords scores [BOS, c1, c2, EOS] exactly, so normalize check via exact conditionals.
        all_candidates = [""] + ["".join(p) for L in (1, 2) for p in itertools.product("ab", repeat=L)]
        scored = dict(tm.score_passwords(lm, tok, all_candidates, batch_size=4))
        self.assertEqual(len(scored), 7)

        # Verify P("") + P("a") + P("b") + sum P(len=2) <= 1.0 (remaining mass is len >= 3).
        p_sum = sum(math.exp(lp) for lp in scored.values())
        self.assertLessEqual(p_sum, 1.0 + 1e-12)
        self.assertGreater(p_sum, 0.3)

        # Manual check for "ab": P(a|BOS) * P(b|a) * P(EOS|b).
        x_ab = np.array([[tok.bos_id, ord("a"), ord("b")]], dtype=np.int32)
        lps = tm._log_softmax(lm(x_ab))
        expected_lp = float(lps[0, 0, ord("a")] + lps[0, 1, ord("b")] + lps[0, 2, tok.eos_id])
        self.assertAlmostEqual(scored["ab"], expected_lp, places=12)

    def test_sampling_greedy_prefix_min_bytes_and_fixed_window(self):
        tok = tm.ByteTokenizer(max_password_bytes=4)
        lm = _ToyCausalLM(tok, [ord("a"), ord("b"), ord("c")])
        seen_shapes = []

        def _wrapped(seqs):
            seen_shapes.append(seqs.shape)
            return lm(seqs)

        # Greedy decoding is deterministic and respects prefix + min_bytes.
        g1 = tm.sample_passwords(
            _wrapped, tok, num_samples=3, batch_size=2, temperature=0.0, prefix="p", min_bytes=2
        )
        g2 = tm.sample_passwords(
            lm, tok, num_samples=3, batch_size=2, temperature=0.0, prefix="p", min_bytes=2
        )
        self.assertEqual(g1, g2)
        self.assertTrue(all(s.startswith("p") and 2 <= len(s) <= 4 for s in g1))
        # Every step passes fixed block_size to prevent XLA retracing.
        self.assertTrue(all(shape[1] == tok.block_size for shape in seen_shapes))

        # Stochastic sampling with top_k / top_p is reproducible with seed.
        s1 = tm.sample_passwords(
            lm, tok, num_samples=10, batch_size=4, temperature=0.9, top_k=2, top_p=0.95, seed=7
        )
        s2 = tm.sample_passwords(
            lm, tok, num_samples=10, batch_size=4, temperature=0.9, top_k=2, top_p=0.95, seed=7
        )
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 10)

        # Guard against infinite loop when model emits only invalid UTF-8 bytes.
        def _bad_utf8(seqs):
            out = np.full((seqs.shape[0], seqs.shape[1], tok.vocab_size), -1e9, dtype=np.float64)
            out[:, :, 0xFF] = 5.0
            return out

        with self.assertRaises(RuntimeError):
            tm.sample_passwords(_bad_utf8, tok, num_samples=2, batch_size=2, temperature=0.0, strict_utf8=True)

    def test_enumerate_top_k_matches_bruteforce_order(self):
        tok = tm.ByteTokenizer(max_password_bytes=2)
        allowed = [ord("a"), ord("b"), ord("c")]
        lm = _ToyCausalLM(tok, allowed)

        # Brute-force all non-empty length 1..2 strings over {'a', 'b', 'c'}.
        all_pw = ["".join(p) for L in (1, 2) for p in itertools.product("abc", repeat=L)]
        truth = sorted(tm.score_passwords(lm, tok, all_pw), key=lambda item: item[1], reverse=True)

        enum_out = tm.enumerate_top_k(lm, tok, max_candidates=6, beam_width=16, min_bytes=1)
        self.assertEqual(len(enum_out), 6)
        self.assertEqual([pw for pw, _ in enum_out], [pw for pw, _ in truth[:6]])
        for (_pw_e, lp_e), (_pw_t, lp_t) in zip(enum_out, truth[:6]):
            self.assertAlmostEqual(lp_e, lp_t, places=10)


class _FakeKerasBackend:
    """Minimal Keras 3 + TF 2.22 API double verifying model construction and flags."""

    def __init__(self, num_gpus=2, compute_capability=(8, 9)):
        self.policy_set = None
        self.flash_enabled = None
        self.xla_jit = None
        self.mem_growth = []
        self.compiled_kwargs = {}
        self.adamw_kwargs = {}
        self.excluded_decay = None
        self.mha_init_kwargs = []
        self.mha_call_kwargs = []
        self.lm_head_kwargs = None
        self.strategy_created = None
        self._num_gpus = num_gpus
        self._cc = compute_capability

        backend = self

        class _DummyLayer:
            def __init__(self, *_args, name=None, **_kwargs):
                self.name = name

            def get_config(self):
                return {"name": self.name}

            def __call__(self, x, *args, **kwargs):
                return {"layer": self.name, "in": x}

        class _Embedding(_DummyLayer):
            pass

        class _LayerNorm(_DummyLayer):
            pass

        class _Dropout(_DummyLayer):
            pass

        class _Dense(_DummyLayer):
            def __init__(self, units, **kwargs):
                super().__init__(name=kwargs.get("name"))
                self.units = units
                if kwargs.get("name") == "lm_head":
                    backend.lm_head_kwargs = dict(units=units, **kwargs)

        class _MHA(_DummyLayer):
            def __init__(self, **kwargs):
                super().__init__(name=kwargs.get("name"))
                backend.mha_init_kwargs.append(dict(kwargs))

            def __call__(self, query, value, **kwargs):
                backend.mha_call_kwargs.append(dict(kwargs))
                return query

        class _Model:
            def __init__(self, inputs=None, outputs=None, name=None):
                self.inputs = inputs
                self.outputs = outputs
                self.name = name

            def compile(self, **kwargs):
                backend.compiled_kwargs = dict(kwargs)

        class _AdamW:
            def __init__(self, **kwargs):
                backend.adamw_kwargs = dict(kwargs)

            def exclude_from_weight_decay(self, var_names=None):
                backend.excluded_decay = list(var_names or [])

        class _Loss:
            def __init__(self, from_logits=False):
                self.from_logits = from_logits

        class _Schedule:
            pass

        self.keras = types.SimpleNamespace(
            Input=lambda shape, dtype, name: {"input": name, "shape": shape, "dtype": dtype},
            Model=_Model,
            layers=types.SimpleNamespace(
                Layer=_DummyLayer,
                Embedding=_Embedding,
                LayerNormalization=_LayerNorm,
                Dropout=_Dropout,
                Dense=_Dense,
                MultiHeadAttention=_MHA,
            ),
            ops=types.SimpleNamespace(
                shape=lambda x: (1, 10, 128),
                arange=lambda start, stop, dtype="int32": list(range(stop)),
                cast=lambda x, dt: x,
                clip=lambda x, lo, hi: x,
                cos=lambda x: x,
                where=lambda c, a, b: a,
            ),
            saving=types.SimpleNamespace(
                register_keras_serializable=lambda package="": (lambda cls: cls)
            ),
            optimizers=types.SimpleNamespace(
                AdamW=_AdamW,
                schedules=types.SimpleNamespace(LearningRateSchedule=_Schedule),
            ),
            losses=types.SimpleNamespace(SparseCategoricalCrossentropy=_Loss),
            mixed_precision=types.SimpleNamespace(
                set_global_policy=lambda name: setattr(backend, "policy_set", name)
            ),
            config=types.SimpleNamespace(
                enable_flash_attention=lambda: setattr(backend, "flash_enabled", True),
                disable_flash_attention=lambda: setattr(backend, "flash_enabled", False),
            ),
            models=types.SimpleNamespace(load_model=lambda path, **_kw: ("loaded", path)),
        )

        gpus = [f"/GPU:{i}" for i in range(num_gpus)]

        class _Mirrored:
            def __init__(self):
                backend.strategy_created = "MirroredStrategy"

        class _MultiWorker:
            def __init__(self):
                backend.strategy_created = "MultiWorkerMirroredStrategy"

        class _OneDev:
            def __init__(self, device=""):
                backend.strategy_created = f"OneDeviceStrategy({device})"

        self.tf = types.SimpleNamespace(
            config=types.SimpleNamespace(
                list_physical_devices=lambda kind: gpus if kind == "GPU" else [],
                threading=types.SimpleNamespace(
                    set_intra_op_parallelism_threads=lambda n: setattr(backend, "intra_threads", n),
                    set_inter_op_parallelism_threads=lambda n: setattr(backend, "inter_threads", n),
                ),
                experimental=types.SimpleNamespace(
                    set_memory_growth=lambda gpu, flag: backend.mem_growth.append((gpu, flag)),
                    get_device_details=lambda _gpu: {"compute_capability": backend._cc},
                ),
                optimizer=types.SimpleNamespace(
                    set_jit=lambda flag: setattr(backend, "xla_jit", bool(flag))
                ),
            ),
            distribute=types.SimpleNamespace(
                MirroredStrategy=_Mirrored,
                MultiWorkerMirroredStrategy=_MultiWorker,
                OneDeviceStrategy=_OneDev,
            ),
        )


class TestMockedKeras3AndCLI(unittest.TestCase):
    def _install(self, num_gpus=2, compute_capability=(8, 9)):
        fake = _FakeKerasBackend(num_gpus=num_gpus, compute_capability=compute_capability)
        prev_tf = sys.modules.get("tensorflow")
        prev_k = sys.modules.get("keras")
        sys.modules["tensorflow"] = fake.tf
        sys.modules["keras"] = fake.keras

        def _restore():
            if prev_tf is None:
                sys.modules.pop("tensorflow", None)
            else:
                sys.modules["tensorflow"] = prev_tf
            if prev_k is None:
                sys.modules.pop("keras", None)
            else:
                sys.modules["keras"] = prev_k

        self.addCleanup(_restore)
        return fake

    def test_runtime_configuration_and_strategies(self):
        fake_ampere = self._install(num_gpus=2, compute_capability=(8, 9))
        info = tm.configure_runtime(
            precision="auto",
            flash_attention=True,
            xla_jit=True,
            cpu_threads=20,
            inter_op_threads=4,
        )
        self.assertEqual(info["policy"], "mixed_bfloat16")
        self.assertTrue(info["flash_attention"])
        self.assertTrue(fake_ampere.xla_jit)
        self.assertEqual(fake_ampere.intra_threads, 20)
        self.assertEqual(fake_ampere.inter_threads, 4)
        self.assertEqual(len(fake_ampere.mem_growth), 2)

        tm.build_strategy("auto")
        self.assertEqual(fake_ampere.strategy_created, "MirroredStrategy")
        tm.build_strategy("multi-worker")
        self.assertEqual(fake_ampere.strategy_created, "MultiWorkerMirroredStrategy")
        tm.build_strategy("gpu")
        self.assertEqual(fake_ampere.strategy_created, "OneDeviceStrategy(/GPU:0)")
        tm.build_strategy("cpu")
        self.assertEqual(fake_ampere.strategy_created, "OneDeviceStrategy(/CPU:0)")

        # Older GPU falls back to mixed_float16 automatically.
        fake_turing = self._install(num_gpus=1, compute_capability=(7, 5))
        info2 = tm.configure_runtime(precision="auto", flash_attention=False, xla_jit=False)
        self.assertEqual(info2["policy"], "mixed_float16")
        self.assertFalse(fake_turing.flash_enabled)
        tm.build_strategy("auto")
        self.assertEqual(fake_turing.strategy_created, "OneDeviceStrategy(/GPU:0)")

        # CPU-only auto picks float32 and OneDeviceStrategy(/CPU:0), rejecting mirrored.
        fake_cpu = self._install(num_gpus=0)
        info3 = tm.configure_runtime(precision="auto")
        self.assertEqual(info3["policy"], "float32")
        tm.build_strategy("auto")
        self.assertEqual(fake_cpu.strategy_created, "OneDeviceStrategy(/CPU:0)")
        with self.assertRaises(RuntimeError):
            tm.build_strategy("mirrored")

    def test_build_and_compile_transformer_wiring(self):
        fake = self._install(num_gpus=2)
        cfg = tm.TransformerConfig.from_preset("tiny")
        # Ensure DecoderBlock receives exact per-head key_dim and float32 lm_head.
        model = tm.build_decoder_transformer(cfg)
        self.assertEqual(model.name, "passgan_decoder_transformer")
        self.assertEqual(len(fake.mha_init_kwargs), cfg.n_layers)
        for mha_kw in fake.mha_init_kwargs:
            self.assertEqual(mha_kw["num_heads"], cfg.n_heads)
            self.assertEqual(mha_kw["key_dim"], cfg.d_model // cfg.n_heads)
            self.assertIsNone(mha_kw["flash_attention"])
        self.assertEqual(fake.lm_head_kwargs["dtype"], "float32")
        self.assertFalse(fake.lm_head_kwargs["use_bias"])

        tm.compile_transformer(
            model,
            learning_rate=3e-4,
            warmup_steps=100,
            total_steps=1000,
            grad_accum_steps=4,
            jit_compile=True,
        )
        self.assertEqual(fake.adamw_kwargs["gradient_accumulation_steps"], 4)
        self.assertTrue(fake.compiled_kwargs["jit_compile"])
        self.assertIn("bias", fake.excluded_decay)

        # Explicitly invoke DecoderBlock.call to confirm causal mask is enabled.
        _Pos, DecoderBlock, _Sched = tm._build_serializable_classes()
        blk = DecoderBlock(d_model=128, n_heads=4, ff_dim=512)
        # Allow dummy dict addition for call verification.
        class _Addable:
            def __add__(self, _other):
                return self
        blk.call(_Addable(), training=True)
        self.assertTrue(fake.mha_call_kwargs[-1]["use_causal_mask"])
        self.assertTrue(fake.mha_call_kwargs[-1]["training"])

        # Verify Keras 3 get_config() serialization fields for all custom objects.
        pos_cfg = _Pos(max_len=33, d_model=128, name="pos").get_config()
        self.assertEqual((pos_cfg["max_len"], pos_cfg["d_model"]), (33, 128))
        blk_cfg = blk.get_config()
        self.assertEqual((blk_cfg["d_model"], blk_cfg["n_heads"], blk_cfg["ff_dim"]), (128, 4, 512))
        sched_cfg = _Sched(peak_lr=3e-4, warmup_steps=100, total_steps=1000, min_lr_ratio=0.1).get_config()
        self.assertEqual((sched_cfg["warmup_steps"], sched_cfg["total_steps"]), (100, 1000))

    def test_train_and_sample_cli_and_resume_params(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "words.txt")
            out_dir = os.path.join(tmp, "out")
            ckpt = os.path.join(out_dir, "checkpoints", "model_10.keras")
            os.makedirs(os.path.dirname(ckpt), exist_ok=True)
            with open(data, "w", encoding="utf-8") as f:
                f.write("secret1\nsecret2\n")
            with open(ckpt, "wb") as f:
                f.write(b"keras")

            args = transformer_train.parse_args(
                [
                    "-i", data,
                    "-o", out_dir,
                    "--preset", "tiny",
                    "--batch-size", "32",
                    "--grad-accum-steps", "4",
                    "--steps", "100",
                    "--strategy", "mirrored",
                    "--precision", "bf16",
                    "--cpu-threads", "20",
                    "--inter-op-threads", "4",
                ]
            )
            transformer_train.save_run_params(out_dir, args)
            transformer_train.save_training_state(out_dir, {"step": 10, "checkpoint": ckpt})

            resumed = transformer_train.parse_args(["-o", out_dir, "--resume", "--steps", "200"])
            self.assertEqual(resumed.preset, "tiny")
            self.assertEqual(resumed.batch_size, 32)
            self.assertEqual(resumed.grad_accum_steps, 4)
            self.assertEqual(resumed.strategy, "mirrored")
            self.assertEqual(resumed.precision, "bf16")
            self.assertEqual(resumed.cpu_threads, 20)
            self.assertEqual(resumed.inter_op_threads, 4)
            self.assertEqual(resumed.steps, 200)  # CLI overrides run_params.txt

            # Sample CLI validation & config auto-discovery.
            cfg_path = os.path.join(out_dir, "transformer_config.json")
            tm.TransformerConfig.from_preset("tiny").save_json(cfg_path)
            self.assertEqual(
                transformer_sample._resolve_config_path(ckpt, None), cfg_path
            )
            s_args = transformer_sample.parse_args(
                ["-m", ckpt, "-n", "50", "--enumerate", "--beam-width", "32"]
            )
            self.assertTrue(s_args.do_enumerate)
            self.assertEqual(s_args.beam_width, 32)

            with self.assertRaises(SystemExit):
                transformer_sample.parse_args(["-m", ckpt, "--temperature", "nan"])
            with self.assertRaises(SystemExit):
                transformer_sample.parse_args(["-m", ckpt, "--score-file", data, "--enumerate"])


    def test_parallel_tf_data_encoder_matches_tokenizer_and_sets_threads(self):
        class _Arr(np.ndarray):
            def set_shape(self, _shape):
                return None

        def _wrap(arr):
            return np.asarray(arr).view(_Arr)

        recorded = {"num_parallel_calls": [], "num_parallel_reads": None, "options": None}

        class _FakeDS:
            def map(self, _fn, num_parallel_calls=None):
                recorded["num_parallel_calls"].append(num_parallel_calls)
                return self

            def filter(self, _fn):
                return self

            def shuffle(self, **_kw):
                return self

            def repeat(self):
                return self

            def batch(self, _bs, drop_remainder=True):
                return self

            def with_options(self, opt):
                recorded["options"] = opt
                return self

            def prefetch(self, _buf):
                return self

        def _text_line(paths, num_parallel_reads=None):
            recorded["num_parallel_reads"] = num_parallel_reads
            return _FakeDS()

        def _decode_raw(strings, _out_type, fixed_length=None):
            rows = []
            for s in strings:
                b = s.encode("utf-8") if isinstance(s, str) else bytes(s)
                padded = b[:fixed_length].ljust(fixed_length, b"\x00")
                rows.append(np.frombuffer(padded, dtype=np.uint8).copy())
            return _wrap(np.stack(rows, axis=0))

        fake_tf = types.SimpleNamespace(
            int32=np.int32,
            uint8=np.uint8,
            float32=np.float32,
            strings=types.SimpleNamespace(
                regex_replace=lambda lines, _pat, _rep: [
                    s.rstrip("\r") for s in lines
                ],
                length=lambda lines, unit="BYTE": _wrap(
                    np.array([len(s.encode("utf-8")) for s in lines], dtype=np.int32)
                ),
            ),
            io=types.SimpleNamespace(decode_raw=_decode_raw),
            fill=lambda shape, val: _wrap(np.full(shape, val, dtype=np.int32)),
            cast=lambda x, dt: _wrap(np.asarray(x, dtype=dt)),
            minimum=lambda a, b: _wrap(np.minimum(a, b)),
            range=lambda n, dtype=np.int32: _wrap(np.arange(n, dtype=dtype)),
            equal=lambda a, b: _wrap(np.equal(a, b)),
            concat=lambda parts, axis=1: _wrap(np.concatenate(parts, axis=axis)),
            where=lambda cond, a, b: _wrap(np.where(cond, a, b)),
            logical_and=lambda a, b: a and b,
            data=types.SimpleNamespace(
                AUTOTUNE=-1,
                TextLineDataset=_text_line,
                Options=lambda: types.SimpleNamespace(
                    threading=types.SimpleNamespace(
                        private_threadpool_size=None,
                        max_intra_op_parallelism=None,
                    ),
                    deterministic=None,
                ),
            ),
        )
        prev_tf = sys.modules.get("tensorflow")
        sys.modules["tensorflow"] = fake_tf
        self.addCleanup(
            lambda: sys.modules.pop("tensorflow", None)
            if prev_tf is None
            else sys.modules.__setitem__("tensorflow", prev_tf)
        )

        # Verify exact bit-for-bit equality with ByteTokenizer (incl. embedded NUL & UTF-8).
        tok = tm.ByteTokenizer(max_password_bytes=5)
        batch_lines = ["ab", "abcde", "a\x00b", "café"]
        x_tf, y_tf, w_tf = transformer_train._encode_byte_batch_tf(
            batch_lines,
            max_bytes=5,
            batch_size=len(batch_lines),
            pad_id=tok.pad_id,
            bos_id=tok.bos_id,
            eos_id=tok.eos_id,
        )
        x_ref, y_ref, w_ref = tok.encode_batch(batch_lines)
        np.testing.assert_array_equal(np.asarray(x_tf), x_ref)
        np.testing.assert_array_equal(np.asarray(y_tf), y_ref)
        np.testing.assert_array_equal(np.asarray(w_tf), w_ref)

        # Verify explicit cpu_threads=20 configures private_threadpool_size & parallel map.
        transformer_train._make_tf_dataset(
            paths=["a.txt", "b.txt"],
            tokenizer=tok,
            batch_size=4,
            shuffle_buffer=100,
            seed=None,
            truncate=False,
            encoding="utf-8",
            cpu_threads=20,
        )
        self.assertEqual(recorded["num_parallel_reads"], 2)
        self.assertEqual(recorded["num_parallel_calls"], [20, 20])
        self.assertEqual(recorded["options"].threading.private_threadpool_size, 20)
        self.assertEqual(recorded["options"].threading.max_intra_op_parallelism, 1)
        self.assertFalse(recorded["options"].deterministic)


@unittest.skipUnless(HAS_TF_KERAS, "TensorFlow and Keras 3 are not installed in this environment")
class TestTransformerTensorFlowIntegration(unittest.TestCase):
    def test_end_to_end_keras_build_fit_save_load(self):
        # Run in a fresh subprocess so legacy TF1 tests (tf.disable_v2_behavior)
        # executed earlier in unittest discovery cannot disable TF2/Keras 3 eager mode.
        import subprocess

        script = (
            "import math, os, sys, tempfile, numpy as np\n"
            f"sys.path.insert(0, {REPO_ROOT!r})\n"
            "import transformer_model as tm\n"
            "import transformer_train as tt\n"
            "cfg = tm.TransformerConfig.from_preset('tiny', max_password_bytes=8)\n"
            "tok = tm.ByteTokenizer(max_password_bytes=8)\n"
            "import tensorflow as tf\n"
            "sample_pw = ['ab', 'abcdefgh', 'café']\n"
            "x_tf, y_tf, w_tf = tt._encode_byte_batch_tf(\n"
            "    tf.constant(sample_pw), max_bytes=8, batch_size=3,\n"
            "    pad_id=tok.pad_id, bos_id=tok.bos_id, eos_id=tok.eos_id\n"
            ")\n"
            "x_ref, y_ref, w_ref = tok.encode_batch(sample_pw)\n"
            "np.testing.assert_array_equal(np.asarray(x_tf), x_ref)\n"
            "np.testing.assert_array_equal(np.asarray(y_tf), y_ref)\n"
            "np.testing.assert_array_equal(np.asarray(w_tf), w_ref)\n"
            "model = tm.build_decoder_transformer(cfg)\n"
            "assert model.count_params() == tm.estimate_param_count(cfg), "
            "(model.count_params(), tm.estimate_param_count(cfg))\n"
            "tm.compile_transformer(model, learning_rate=1e-3, warmup_steps=2, "
            "total_steps=5, jit_compile=False)\n"
            "x, y, w = tok.encode_batch(['pass', 'word', '1234', 'test'])\n"
            "hist = model.fit(x, y, sample_weight=w, epochs=2, batch_size=2, verbose=0)\n"
            "assert math.isfinite(float(hist.history['loss'][-1]))\n"
            "with tempfile.TemporaryDirectory() as tmp:\n"
            "    path = os.path.join(tmp, 'tiny.keras')\n"
            "    model.save(path)\n"
            "    reloaded = tm.load_transformer_model(path)\n"
            "    np.testing.assert_allclose(\n"
            "        np.asarray(model(x, training=False)),\n"
            "        np.asarray(reloaded(x, training=False)),\n"
            "        atol=1e-5,\n"
            "    )\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"Isolated TF2/Keras 3 test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
