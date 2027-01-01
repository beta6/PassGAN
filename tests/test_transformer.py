"""Unit tests for the Keras 3 / TF 2.22+ byte-level decoder-only Transformer."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import itertools
import json
import math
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
        for preset in ("tiny", "micro", "mini", "small", "medium", "large"):
            cfg = tm.TransformerConfig.from_preset(preset)
            tm.validate_transformer_config(cfg)
            n_params = tm.estimate_param_count(cfg)
            self.assertGreater(n_params, 0)

        self.assertEqual(tm.align_vocab_size(259, 8), 264)
        self.assertEqual(tm.align_vocab_size(259, 16), 272)
        self.assertEqual(tm.align_vocab_size(259, 64), 320)
        self.assertEqual(tm.TransformerConfig.from_preset("micro", vocab_align=8).vocab_size, 264)
        micro_params = tm.estimate_param_count(tm.TransformerConfig.from_preset("micro"))
        mini_params = tm.estimate_param_count(tm.TransformerConfig.from_preset("mini"))
        self.assertTrue(2_500_000 <= micro_params <= 4_500_000, msg=f"micro={micro_params}")
        self.assertTrue(9_000_000 <= mini_params <= 13_000_000, msg=f"mini={mini_params}")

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

    def test_streaming_step_logits_and_oom_backoff(self):
        class ResourceExhaustedError(RuntimeError):
            pass

        tok = tm.ByteTokenizer(max_password_bytes=4)
        lm = _ToyCausalLM(tok, [ord("a"), ord("b"), ord("c")])
        step_calls = []

        def _step_fn(seqs, pos_idx):
            step_calls.append((seqs.shape, pos_idx))
            if seqs.shape[0] > 2:
                raise ResourceExhaustedError("simulated OOM")
            return lm(seqs)[:, pos_idx, :].astype(np.float32)

        def _never_full(_seqs):
            raise AssertionError("full next_logits_fn should not be called when step_logits_fn is set")

        batches = list(
            tm.iter_sampled_passwords(
                _never_full,
                tok,
                num_samples=5,
                batch_size=4,
                temperature=0.0,
                min_bytes=1,
                step_logits_fn=_step_fn,
                adaptive_batch=True,
            )
        )
        self.assertEqual(sum(len(b) for b in batches), 5)
        self.assertTrue(all(len(b) <= 2 for b in batches))
        self.assertTrue(any(shape[0] == 4 for shape, _ in step_calls))
        self.assertTrue(all(shape[1] == tok.block_size for shape, _ in step_calls))

        # Exact equality with single-batch non-OOM sampling under the same seed.
        ref = tm.sample_passwords(
            lm, tok, num_samples=5, batch_size=2, temperature=0.8, seed=11
        )
        streamed = list(
            tm.iter_sampled_passwords(
                lm, tok, num_samples=5, batch_size=2, temperature=0.8, seed=11
            )
        )
        self.assertEqual([pw for b in streamed for pw in b], ref)

        # Lazy streaming scoring with float32 logits + OOM backoff.
        score_calls = []

        def _score_fn(x):
            score_calls.append(x.shape[0])
            if x.shape[0] > 2:
                raise ResourceExhaustedError("simulated score OOM")
            return lm(x).astype(np.float32)

        gen_input = (pw for pw in ("a", "ab", "abc", "ba", "too_long_password"))
        streamed_scores = list(
            tm.iter_scored_passwords(_score_fn, tok, gen_input, batch_size=4, adaptive_batch=True)
        )
        ref_scores = tm.score_passwords(lm, tok, ["a", "ab", "abc", "ba"], batch_size=2)
        self.assertEqual(len(streamed_scores), 4)
        self.assertIn(4, score_calls)
        for (pw_s, lp_s), (pw_r, lp_r) in zip(streamed_scores, ref_scores):
            self.assertEqual(pw_s, pw_r)
            self.assertAlmostEqual(lp_s, lp_r, places=5)

        # Chunked beam enumeration respects batch_size and OOM backoff.
        enum_batches = []

        def _enum_step(seqs, pos_idx):
            enum_batches.append(seqs.shape[0])
            if seqs.shape[0] > 2:
                raise ResourceExhaustedError("simulated enum OOM")
            return lm(seqs)[:, pos_idx, :]

        tok2 = tm.ByteTokenizer(max_password_bytes=2)
        lm2 = _ToyCausalLM(tok2, [ord("a"), ord("b"), ord("c")])
        expected_enum = tm.enumerate_top_k(lm2, tok2, max_candidates=6, beam_width=8, min_bytes=1)
        chunked_enum = tm.enumerate_top_k(
            _never_full,
            tok2,
            max_candidates=6,
            beam_width=8,
            min_bytes=1,
            batch_size=3,
            step_logits_fn=_enum_step,
            adaptive_batch=True,
        )
        self.assertEqual(chunked_enum, expected_enum)
        self.assertTrue(all(bsz <= 3 for bsz in enum_batches))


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

        # Pre-Volta GPU (Pascal SM 6.1) stays float32 instead of slow software fp16.
        fake_pascal = self._install(num_gpus=1, compute_capability=(6, 1))
        info_pascal = tm.configure_runtime(precision="auto", flash_attention=True, xla_jit=False)
        self.assertEqual(info_pascal["policy"], "float32")
        self.assertEqual(fake_pascal.policy_set, "float32")

        # If backend reports is_flash_attention_enabled() == None, runtime logs False honestly.
        fake_noflash = self._install(num_gpus=1, compute_capability=(8, 6))
        fake_noflash.keras.config.is_flash_attention_enabled = lambda: None
        info_nf = tm.configure_runtime(precision="auto", flash_attention=True, xla_jit=False)
        self.assertFalse(info_nf["flash_attention"])

        # Backend selector checks invalid values and missing jax cleanly.
        self.assertEqual(tm.configure_keras_backend("tensorflow"), "tensorflow")
        with self.assertRaises(ValueError):
            tm.configure_keras_backend("torch")
        with mock.patch("importlib.util.find_spec", return_value=None):
            with self.assertRaises(RuntimeError):
                tm.configure_keras_backend("jax")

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
            steps_per_execution=16,
        )
        self.assertEqual(fake.adamw_kwargs["gradient_accumulation_steps"], 4)
        self.assertTrue(fake.compiled_kwargs["jit_compile"])
        self.assertEqual(fake.compiled_kwargs["steps_per_execution"], 16)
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
                    "--steps-per-execution", "8",
                    "--vocab-align", "16",
                    "--backend", "tensorflow",
                    "--strategy", "mirrored",
                    "--precision", "bf16",
                    "--cpu-threads", "20",
                    "--inter-op-threads", "4",
                ]
            )
            self.assertEqual(args.steps_per_execution, 8)
            self.assertEqual(args.vocab_align, 16)
            self.assertEqual(args.backend, "tensorflow")
            self.assertEqual(transformer_train.build_config_from_args(args).vocab_size, 272)
            transformer_train.save_run_params(out_dir, args)
            transformer_train.save_training_state(out_dir, {"step": 10, "checkpoint": ckpt})

            resumed = transformer_train.parse_args(["-o", out_dir, "--resume", "--steps", "200"])
            self.assertEqual(resumed.preset, "tiny")
            self.assertEqual(resumed.batch_size, 32)
            self.assertEqual(resumed.grad_accum_steps, 4)
            self.assertEqual(resumed.steps_per_execution, 8)
            self.assertEqual(resumed.vocab_align, 16)
            self.assertEqual(resumed.backend, "tensorflow")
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
                ["-m", ckpt, "-n", "50", "--enumerate", "--beam-width", "32", "--no-kv-cache", "--backend", "tensorflow"]
            )
            self.assertTrue(s_args.do_enumerate)
            self.assertEqual(s_args.beam_width, 32)
            self.assertTrue(s_args.no_kv_cache)
            self.assertEqual(s_args.backend, "tensorflow")

            err_buf = io.StringIO()
            with redirect_stderr(err_buf), self.assertRaises(SystemExit):
                transformer_sample.parse_args(["-m", ckpt, "--temperature", "nan"])
            self.assertIn("--temperature must be finite and >= 0.", err_buf.getvalue())

            err_buf = io.StringIO()
            with redirect_stderr(err_buf), self.assertRaises(SystemExit):
                transformer_sample.parse_args(["-m", ckpt, "--score-file", data, "--enumerate"])
            self.assertIn("Use either --score-file or --enumerate, not both.", err_buf.getvalue())

    def test_sample_stdio_output_low_memory_and_external_sort(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            ckpt = os.path.join(out_dir, "checkpoints", "model_1.keras")
            os.makedirs(os.path.dirname(ckpt), exist_ok=True)
            with open(ckpt, "wb") as f:
                f.write(b"keras")
            cfg = tm.TransformerConfig.from_preset("tiny", max_password_bytes=4)
            cfg.save_json(os.path.join(out_dir, "transformer_config.json"))
            tok = tm.ByteTokenizer(max_password_bytes=4)
            lm = _ToyCausalLM(tok, [ord("a"), ord("b"), ord("c")])

            # CLI flag parsing for stdout / stderr / low-memory / conflicts.
            a_stdout = transformer_sample.parse_args(["-m", ckpt, "--stdout", "--low-memory"])
            self.assertEqual(a_stdout.output_kind, "stdout")
            self.assertEqual(a_stdout.batch_size, transformer_sample.DEFAULT_LOW_MEM_BATCH_SIZE)
            self.assertEqual(a_stdout.sort_chunk_size, transformer_sample.DEFAULT_LOW_MEM_SORT_CHUNK_SIZE)
            self.assertTrue(a_stdout.no_xla)

            a_dash = transformer_sample.parse_args(["-m", ckpt, "-o", "-"])
            self.assertEqual(a_dash.output_kind, "stdout")
            a_err = transformer_sample.parse_args(["-m", ckpt, "--stderr"])
            self.assertEqual(a_err.output_kind, "stderr")
            a_err_o = transformer_sample.parse_args(["-m", ckpt, "-o", "stderr"])
            self.assertEqual(a_err_o.output_kind, "stderr")

            for bad in (
                ["-m", ckpt, "--stdout", "--stderr"],
                ["-m", ckpt, "--stdout", "-o", os.path.join(tmp, "x.txt")],
                ["-m", ckpt, "--stdout", "--append"],
                ["-m", ckpt, "--stderr", "--append"],
                ["-m", ckpt, "--flush-every", "0"],
                ["-m", ckpt, "--sort-chunk-size", "0"],
                ["-m", ckpt, "--cpu-threads", "0"],
            ):
                with redirect_stderr(io.StringIO()), self.assertRaises(
                    SystemExit, msg=f"Should reject {bad}"
                ):
                    transformer_sample.parse_args(bad)

            def _fake_make_logits(_model, block_size, jit_compile=True):
                self.assertEqual(block_size, cfg.block_size)
                return lm, (lambda seqs, pos_idx: lm(seqs)[:, pos_idx, :])

            with (
                mock.patch.object(tm, "configure_runtime", return_value={"policy": "float32"}),
                mock.patch.object(tm, "load_transformer_model", return_value=object()),
                mock.patch.object(transformer_sample, "_make_keras_logits_fn", side_effect=_fake_make_logits),
                mock.patch.object(transformer_sample, "_make_keras_kv_batch_sampler", return_value=None),
                mock.patch.object(transformer_sample, "_make_keras_batch_sampler", return_value=None),
                mock.patch.object(transformer_sample, "_make_keras_batch_scorer", return_value=None),
            ):
                # --stdout: candidates only on stdout, logs only on stderr.
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc = transformer_sample.main(
                        ["-m", ckpt, "-n", "4", "-b", "2", "--temperature", "0.0", "--stdout", "--no-color"]
                    )
                self.assertEqual(rc, 0)
                lines = [ln for ln in out_buf.getvalue().splitlines() if ln]
                self.assertEqual(len(lines), 4)
                self.assertNotIn("[INFO", out_buf.getvalue())
                self.assertIn("Wrote 4 sampled passwords to stdout", err_buf.getvalue())

                # --stderr: candidates only on stderr, logs only on stdout.
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc = transformer_sample.main(
                        ["-m", ckpt, "-n", "3", "-b", "2", "--temperature", "0.0", "--stderr", "--no-color"]
                    )
                self.assertEqual(rc, 0)
                lines = [ln for ln in err_buf.getvalue().splitlines() if ln]
                self.assertEqual(len(lines), 3)
                self.assertNotIn("[INFO", err_buf.getvalue())
                self.assertIn("Wrote 3 sampled passwords to stderr", out_buf.getvalue())

                # External merge sort with small chunk size matches full descending order (and keeps tabs).
                score_in = os.path.join(tmp, "candidates.txt")
                scored_out = os.path.join(tmp, "scored.tsv")
                cands = ["abc", "a", "ab", "c\tb", "ba", "bb"]
                with open(score_in, "w", encoding="utf-8") as f:
                    f.write("\n".join(cands) + "\n")
                expected = sorted(tm.score_passwords(lm, tok, cands), key=lambda item: item[1], reverse=True)
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    rc = transformer_sample.main(
                        [
                            "-m", ckpt,
                            "--score-file", score_in,
                            "-b", "2",
                            "--sort-chunk-size", "2",
                            "-o", scored_out,
                            "--no-color",
                        ]
                    )
                self.assertEqual(rc, 0)
                with open(scored_out, "r", encoding="utf-8") as f:
                    got_lines = [ln.rstrip("\n") for ln in f]
                self.assertEqual(got_lines, [f"{lp:.6f}\t{pw}" for pw, lp in expected])

                # --score-file --no-sort --stdout preserves input order cleanly.
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc = transformer_sample.main(
                        ["-m", ckpt, "--score-file", score_in, "--no-sort", "-b", "2", "--stdout", "--no-color"]
                    )
                self.assertEqual(rc, 0)
                unsorted_pws = [ln.split("\t", 1)[1] for ln in out_buf.getvalue().splitlines()]
                self.assertEqual(unsorted_pws, cands)

                # BrokenPipeError exits cleanly with 0.
                class _BrokenStream:
                    def write(self, _data):
                        raise BrokenPipeError()

                    def flush(self):
                        pass

                    def isatty(self):
                        return False

                with redirect_stdout(_BrokenStream()), redirect_stderr(io.StringIO()):
                    rc = transformer_sample.main(
                        ["-m", ckpt, "-n", "2", "-b", "2", "--stdout", "--no-color"]
                    )
                self.assertEqual(rc, 0)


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

        # Verify explicit cpu_threads=20 configures private_threadpool_size & single batched map.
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
        self.assertEqual(recorded["num_parallel_calls"], [20])
        self.assertEqual(recorded["options"].threading.private_threadpool_size, 20)
        self.assertEqual(recorded["options"].threading.max_intra_op_parallelism, 1)
        self.assertFalse(recorded["options"].deterministic)

    def test_low_memory_training_sampling_and_checkpoint_retention(self):
        import sample as legacy_sample

        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "words.txt")
            out_dir = os.path.join(tmp, "out")
            ckpt_dir = os.path.join(out_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            with open(data, "w", encoding="utf-8") as f:
                f.write("alpha\nbeta\n")
            cfg = tm.TransformerConfig.from_preset("tiny", max_password_bytes=8)
            cfg.save_json(os.path.join(out_dir, "transformer_config.json"))
            dummy_ckpt = os.path.join(ckpt_dir, "model_10.keras")
            with open(dummy_ckpt, "wb") as f:
                f.write(b"keras")

            # transformer_train --low-memory defaults + explicit override + run_params resume.
            t_low = transformer_train.parse_args(
                ["-i", data, "-o", out_dir, "--preset", "tiny", "--low-memory"]
            )
            self.assertEqual(t_low.batch_size, 32)
            self.assertEqual(t_low.grad_accum_steps, 8)
            self.assertEqual(t_low.shuffle_buffer, 8192)
            self.assertEqual(t_low.prefetch_buffer, 1)
            self.assertEqual(t_low.keep_checkpoints, 2)
            self.assertTrue(t_low.no_xla)
            self.assertLessEqual(t_low.cpu_threads, 4)
            self.assertEqual(t_low.inter_op_threads, 2)
            with redirect_stdout(io.StringIO()):
                transformer_train.save_run_params(out_dir, t_low)
            transformer_train.save_training_state(out_dir, {"step": 10, "checkpoint": dummy_ckpt})
            t_res = transformer_train.parse_args(["-o", out_dir, "--resume", "-b", "16"])
            self.assertEqual(t_res.batch_size, 16)
            self.assertEqual(t_res.grad_accum_steps, 8)
            self.assertEqual(t_res.prefetch_buffer, 1)
            self.assertEqual(t_res.keep_checkpoints, 2)

            for bad in (
                ["-i", data, "-o", out_dir, "--keep-checkpoints", "0"],
                ["-i", data, "-o", out_dir, "--prefetch-buffer", "-1"],
            ):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    transformer_train.parse_args(bad)

            # Atomic checkpoint save calls model.save ONCE and hard-links latest.keras.
            save_calls = []

            class _FakeModel:
                def save(self, path):
                    save_calls.append(path)
                    assert path.endswith(".keras"), f"Expected .keras extension, got {path}"
                    with open(path, "wb") as fh:
                        fh.write(f"weights:{len(save_calls)}".encode("utf-8"))

            fm = _FakeModel()
            latest = os.path.join(ckpt_dir, "latest.keras")
            for step in (100, 200, 300):
                sp = os.path.join(ckpt_dir, f"model_{step}.keras")
                transformer_train._atomic_save_model_and_latest(fm, sp, latest)
            self.assertEqual(len(save_calls), 3)
            self.assertTrue(os.path.isfile(latest))
            with open(latest, "rb") as fh:
                self.assertEqual(fh.read(), b"weights:3")

            pruned = transformer_train._prune_old_checkpoints(
                ckpt_dir, keep_last=2, protected_path=os.path.join(ckpt_dir, "model_300.keras")
            )
            self.assertEqual(len(pruned), 2)  # removes model_10 and model_100
            remaining = sorted(os.listdir(ckpt_dir))
            self.assertEqual(remaining, ["latest.keras", "model_200.keras", "model_300.keras"])

            # _make_tf_dataset skips .prefetch() when prefetch_buffer=0 and passes 1 otherwise.
            seen_prefetch = []

            class _PrefetchDS:
                def map(self, *_a, **_kw):
                    return self

                def filter(self, *_a, **_kw):
                    return self

                def shuffle(self, **_kw):
                    return self

                def repeat(self):
                    return self

                def batch(self, *_a, **_kw):
                    return self

                def with_options(self, _opt):
                    return self

                def prefetch(self, val):
                    seen_prefetch.append(val)
                    return self

            fake_tf = types.SimpleNamespace(
                data=types.SimpleNamespace(
                    AUTOTUNE=-1,
                    TextLineDataset=lambda *_a, **_kw: _PrefetchDS(),
                    Options=lambda: types.SimpleNamespace(
                        threading=types.SimpleNamespace(
                            private_threadpool_size=None,
                            max_intra_op_parallelism=None,
                        ),
                        deterministic=None,
                    ),
                ),
                config=types.SimpleNamespace(
                    set_visible_devices=lambda devs, kind: seen_prefetch.append(("hide", devs, kind))
                ),
            )
            tok = tm.ByteTokenizer(max_password_bytes=8)
            prev_tf = sys.modules.get("tensorflow")
            sys.modules["tensorflow"] = fake_tf
            try:
                transformer_train._make_tf_dataset(
                    [data], tok, batch_size=4, shuffle_buffer=0, seed=None,
                    truncate=False, encoding="utf-8", cpu_threads=2, prefetch_buffer=0,
                )
                self.assertEqual(seen_prefetch, [])
                transformer_train._make_tf_dataset(
                    [data], tok, batch_size=4, shuffle_buffer=0, seed=None,
                    truncate=False, encoding="utf-8", cpu_threads=2, prefetch_buffer=1,
                )
                self.assertEqual(seen_prefetch, [1])
                with redirect_stdout(io.StringIO()):
                    transformer_sample._hide_gpus_for_cpu_mode("cpu")
                self.assertEqual(seen_prefetch[-1], ("hide", [], "GPU"))
            finally:
                if prev_tf is None:
                    sys.modules.pop("tensorflow", None)
                else:
                    sys.modules["tensorflow"] = prev_tf

            # transformer_sample --low-memory caps beam_width & threads and supports --device cpu.
            s_low = transformer_sample.parse_args(
                ["-m", latest, "--low-memory", "--device", "cpu"]
            )
            self.assertEqual(s_low.batch_size, 64)
            self.assertEqual(s_low.beam_width, 64)
            self.assertEqual(s_low.device, "cpu")
            self.assertLessEqual(s_low.cpu_threads, 4)
            self.assertEqual(s_low.inter_op_threads, 2)
            self.assertTrue(s_low.no_xla)

            # legacy sample.py --low-memory sets batch=16 & flush_every=10 without breaking explicit -b.
            stub_dir = os.path.join(tmp, "legacy")
            os.makedirs(stub_dir, exist_ok=True)
            stub_ckpt = os.path.join(stub_dir, "m.ckpt")
            for p in (
                stub_ckpt + ".meta",
                stub_ckpt + ".index",
                os.path.join(stub_dir, "charmap.pickle"),
                os.path.join(stub_dir, "inv_charmap.pickle"),
            ):
                with open(p, "wb") as fh:
                    fh.write(b"")
            l_low = legacy_sample.parse_args(["-i", stub_dir, "-c", stub_ckpt, "--low-memory"])
            self.assertEqual(l_low.batch_size, 16)
            self.assertEqual(l_low.flush_every, 10)
            l_ovr = legacy_sample.parse_args(
                ["-i", stub_dir, "-c", stub_ckpt, "--low-memory", "-b", "32"]
            )
            self.assertEqual(l_ovr.batch_size, 32)
            self.assertEqual(l_ovr.flush_every, 10)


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
            "    import transformer_sample as ts\n"
            "    logits_fn, step_fn = ts._make_keras_logits_fn(\n"
            "        reloaded, block_size=cfg.block_size, jit_compile=False\n"
            "    )\n"
            "    s_out = list(tm.iter_sampled_passwords(\n"
            "        logits_fn, tok, num_samples=4, batch_size=2, temperature=0.0,\n"
            "        min_bytes=1, strict_utf8=False, step_logits_fn=step_fn\n"
            "    ))\n"
            "    assert sum(len(b) for b in s_out) == 4\n"
            "    sc_stream = list(tm.iter_scored_passwords(\n"
            "        logits_fn, tok, (p for p in ['pass', 'word', '1234']), batch_size=2\n"
            "    ))\n"
            "    sc_ref = tm.score_passwords(logits_fn, tok, ['pass', 'word', '1234'], batch_size=3)\n"
            "    assert [p for p, _ in sc_stream] == [p for p, _ in sc_ref]\n"
            "    np.testing.assert_allclose(\n"
            "        [lp for _, lp in sc_stream], [lp for _, lp in sc_ref], atol=1e-5\n"
            "    )\n"
            "    enum_ref = tm.enumerate_top_k(logits_fn, tok, max_candidates=4, beam_width=6, min_bytes=1)\n"
            "    enum_step = tm.enumerate_top_k(\n"
            "        logits_fn, tok, max_candidates=4, beam_width=6, min_bytes=1,\n"
            "        batch_size=2, step_logits_fn=step_fn\n"
            "    )\n"
            "    assert [p for p, _ in enum_step] == [p for p, _ in enum_ref]\n"
            "    np.testing.assert_allclose(\n"
            "        [lp for _, lp in enum_step], [lp for _, lp in enum_ref], atol=1e-5\n"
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

    def test_cross_policy_bfloat16_reload_under_float32_and_fp16(self):
        import subprocess

        script = (
            "import os, sys, tempfile, numpy as np, keras\n"
            f"sys.path.insert(0, {REPO_ROOT!r})\n"
            "import transformer_model as tm\n"
            "import transformer_sample as ts\n"
            "cfg = tm.TransformerConfig.from_preset('tiny', max_password_bytes=8)\n"
            "tok = tm.ByteTokenizer(max_password_bytes=8)\n"
            "x, _y, _w = tok.encode_batch(['pass', 'word'])\n"
            "keras.mixed_precision.set_global_policy('mixed_bfloat16')\n"
            "m_bf16 = tm.build_decoder_transformer(cfg)\n"
            "ref_out = np.asarray(m_bf16(x, training=False), dtype=np.float32)\n"
            "with tempfile.TemporaryDirectory() as tmp:\n"
            "    path = os.path.join(tmp, 'bf16.keras')\n"
            "    m_bf16.save(path)\n"
            "    for pol in ('float32', 'mixed_float16', 'mixed_bfloat16'):\n"
            "        keras.mixed_precision.set_global_policy(pol)\n"
            "        reloaded = tm.load_transformer_model(path)\n"
            "        out = np.asarray(reloaded(x, training=False), dtype=np.float32)\n"
            "        assert np.all(np.isfinite(out)), pol\n"
            "        np.testing.assert_allclose(out, ref_out, atol=2e-2, err_msg=pol)\n"
            "        logits_fn, step_fn = ts._make_keras_logits_fn(\n"
            "            reloaded, block_size=cfg.block_size, jit_compile=False\n"
            "        )\n"
            "        batches = list(tm.iter_sampled_passwords(\n"
            "            logits_fn, tok, num_samples=2, batch_size=2,\n"
            "            temperature=0.0, min_bytes=1, strict_utf8=False,\n"
            "            step_logits_fn=step_fn\n"
            "        ))\n"
            "        assert sum(len(b) for b in batches) == 2, pol\n"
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
            msg=f"Cross-policy reload test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_fast_tf_batch_sampler_parity_and_top_k_top_p(self):
        import subprocess

        script = (
            "import sys, numpy as np\n"
            f"sys.path.insert(0, {REPO_ROOT!r})\n"
            "import transformer_model as tm\n"
            "import transformer_sample as ts\n"
            "cfg = tm.TransformerConfig.from_preset('tiny', max_password_bytes=8)\n"
            "tok = tm.ByteTokenizer(max_password_bytes=8)\n"
            "model = tm.build_decoder_transformer(cfg)\n"
            "logits_fn, _step_fn = ts._make_keras_logits_fn(model, block_size=cfg.block_size, jit_compile=False)\n"
            "# Greedy on-graph sampler matches vectorized NumPy sampling exactly.\n"
            "ref_g = tm.sample_passwords(\n"
            "    logits_fn, tok, num_samples=4, batch_size=2, temperature=0.0,\n"
            "    prefix='ab', min_bytes=3, strict_utf8=False\n"
            ")\n"
            "fast_g_fn = ts._make_keras_batch_sampler(\n"
            "    model, tok, temperature=0.0, top_k=None, top_p=None,\n"
            "    prefix='ab', min_bytes=3, jit_compile=False\n"
            ")\n"
            "fast_g = tm.sample_passwords(\n"
            "    logits_fn, tok, num_samples=4, batch_size=2, temperature=0.0,\n"
            "    prefix='ab', min_bytes=3, strict_utf8=False, sample_batch_fn=fast_g_fn\n"
            ")\n"
            "assert fast_g == ref_g, (fast_g, ref_g)\n"
            "# Stochastic top_k + top_p on-graph sampler is reproducible with seed.\n"
            "fast_s_fn = ts._make_keras_batch_sampler(\n"
            "    model, tok, temperature=0.9, top_k=16, top_p=0.95,\n"
            "    prefix='p', min_bytes=2, jit_compile=False\n"
            ")\n"
            "s1 = tm.sample_passwords(\n"
            "    logits_fn, tok, num_samples=6, batch_size=4, temperature=0.9, top_k=16, top_p=0.95,\n"
            "    prefix='p', min_bytes=2, strict_utf8=False, seed=7, sample_batch_fn=fast_s_fn\n"
            ")\n"
            "s2 = tm.sample_passwords(\n"
            "    logits_fn, tok, num_samples=6, batch_size=4, temperature=0.9, top_k=16, top_p=0.95,\n"
            "    prefix='p', min_bytes=2, strict_utf8=False, seed=7, sample_batch_fn=fast_s_fn\n"
            ")\n"
            "assert s1 == s2 and len(s1) == 6 and all(x.startswith('p') for x in s1), (s1, s2)\n"
            "# Verify fast top_k-only path and fast decoder parity with ByteTokenizer.decode_tokens.\n"
            "fast_k_fn = ts._make_keras_batch_sampler(\n"
            "    model, tok, temperature=1.0, top_k=8, top_p=None,\n"
            "    prefix='', min_bytes=1, jit_compile=False\n"
            ")\n"
            "seqs, lens = fast_k_fn(4, (11, 23))\n"
            "assert seqs.shape == (4, cfg.block_size) and lens.shape == (4,)\n"
            "fast_dec = tm._decode_generated_batch(seqs, lens, min_bytes=1, strict_utf8=False, remaining=4)\n"
            "ref_dec = [tok.decode_tokens(seqs[i, :int(lens[i])].tolist(), strict_utf8=False) for i in range(4)]\n"
            "assert fast_dec == ref_dec, (fast_dec, ref_dec)\n"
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
            msg=f"Fast TF batch sampler test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_gpu_batch_scorer_async_writer_and_ascii_fast_path(self):
        import subprocess

        tok = tm.ByteTokenizer(max_password_bytes=6)
        # Mixed ASCII, valid UTF-8 ("café"), invalid UTF-8 (0xFF), and empty row.
        rows = [
            [tok.bos_id, ord("a"), ord("b"), ord("c"), tok.pad_id, tok.pad_id, tok.pad_id],
            [tok.bos_id, *("café".encode("utf-8")), tok.pad_id],
            [tok.bos_id, 0xFF, 0xFE, tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id],
            [tok.bos_id, tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id],
        ]
        seqs = np.array(rows, dtype=np.int32)
        lens = np.array([4, 6, 3, 1], dtype=np.int32)
        strict_b = tm._encode_generated_batch_bytes(seqs, lens, min_bytes=1, strict_utf8=True, remaining=10)
        self.assertEqual(strict_b, [b"abc", "café".encode("utf-8")])
        relaxed_b = tm._encode_generated_batch_bytes(seqs, lens, min_bytes=0, strict_utf8=False, remaining=10)
        self.assertEqual(len(relaxed_b), 4)
        self.assertEqual(relaxed_b[0], b"abc")
        self.assertEqual(relaxed_b[3], b"")

        # Pure ASCII fast path + remaining cap.
        ascii_seqs = np.array(
            [
                [tok.bos_id, ord("x"), ord("1"), tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id],
                [tok.bos_id, ord("y"), ord("2"), tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id],
            ],
            dtype=np.int32,
        )
        ascii_lens = np.array([3, 3], dtype=np.int32)
        self.assertEqual(
            tm._encode_generated_batch_bytes(ascii_seqs, ascii_lens, min_bytes=1, strict_utf8=True, remaining=1),
            [b"x1"],
        )

        # Async writer: exact count with remainder after skipped invalid UTF-8 + OOM halving.
        class ResourceExhaustedError(RuntimeError):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "async_out.txt")
            calls = []

            def _fake_sampler(cur_bsz, _seed_pair):
                calls.append(cur_bsz)
                if cur_bsz > 2:
                    raise ResourceExhaustedError("simulated OOM")
                # First valid batch of 2 contains 1 invalid UTF-8 row so writer triggers remainder.
                if sum(1 for c in calls if c <= 2) == 1 and cur_bsz == 2:
                    return (
                        np.array(
                            [
                                [tok.bos_id, ord("o"), ord("k"), tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id],
                                [tok.bos_id, 0xFF, tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id],
                            ],
                            dtype=np.int32,
                        ),
                        np.array([3, 2], dtype=np.int32),
                    )
                return (
                    np.tile(
                        np.array([[tok.bos_id, ord("z"), ord("9"), tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id]], dtype=np.int32),
                        (cur_bsz, 1),
                    ),
                    np.full((cur_bsz,), 3, dtype=np.int32),
                )

            ns = argparse.Namespace(
                num_samples=5,
                batch_size=4,
                min_bytes=1,
                allow_invalid_utf8=False,
                seed=1,
                output=out_path,
                append=False,
            )
            rep = transformer_sample.console.ProgressReporter(
                label="Sampling", total=5, interval_seconds=60.0,
                logger=transformer_sample.console.ConsoleLogger(no_color=True, stream=io.StringIO()),
            )
            with redirect_stdout(io.StringIO()):
                written = transformer_sample._run_async_batch_sampling(
                    _fake_sampler, tok, ns, output_kind="file", flush_every=1, reporter=rep
                )
            self.assertEqual(written, 5)
            self.assertIn(4, calls)
            with open(out_path, "rb") as f:
                self.assertEqual(f.read().splitlines(), [b"ok", b"z9", b"z9", b"z9", b"z9"])

            # Empty-batch guard propagates RuntimeError from writer thread.
            def _all_bad(cur_bsz, _seed_pair):
                return (
                    np.full((cur_bsz, tok.block_size), 0xFF, dtype=np.int32),
                    np.full((cur_bsz,), 3, dtype=np.int32),
                )

            ns2 = argparse.Namespace(
                num_samples=2, batch_size=2, min_bytes=1, allow_invalid_utf8=False,
                seed=1, output=os.path.join(tmp, "bad.txt"), append=False,
            )
            with self.assertRaises(RuntimeError):
                transformer_sample._run_async_batch_sampling(
                    _all_bad, tok, ns2, output_kind="file", flush_every=1, reporter=rep
                )

            # BrokenPipeError propagates cleanly from writer thread.
            class _BrokenPipeStream:
                def write(self, _data):
                    raise BrokenPipeError()

                def flush(self):
                    pass

            ns3 = argparse.Namespace(
                num_samples=2, batch_size=2, min_bytes=1, allow_invalid_utf8=False,
                seed=1, output="stdout", append=False,
            )
            with redirect_stdout(_BrokenPipeStream()), self.assertRaises(BrokenPipeError):
                transformer_sample._run_async_batch_sampling(
                    lambda b, _s: (
                        np.tile(
                            np.array([[tok.bos_id, ord("a"), tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id, tok.pad_id]], dtype=np.int32),
                            (b, 1),
                        ),
                        np.full((b,), 2, dtype=np.int32),
                    ),
                    tok, ns3, output_kind="stdout", flush_every=1, reporter=rep,
                )

        # Real TF2/Keras 3 parity check for _make_keras_batch_scorer (nojit & XLA).
        script = (
            "import sys, numpy as np\n"
            f"sys.path.insert(0, {REPO_ROOT!r})\n"
            "import transformer_model as tm\n"
            "import transformer_sample as ts\n"
            "cfg = tm.TransformerConfig.from_preset('tiny', max_password_bytes=8)\n"
            "tok = tm.ByteTokenizer(max_password_bytes=8)\n"
            "model = tm.build_decoder_transformer(cfg)\n"
            "logits_fn, _step_fn = ts._make_keras_logits_fn(model, block_size=cfg.block_size, jit_compile=False)\n"
            "cands = ['a', 'pass', 'abcdefgh', 'café']\n"
            "ref = tm.score_passwords(logits_fn, tok, cands, batch_size=4)\n"
            "for jit in (False, True):\n"
            "    s_fn = ts._make_keras_batch_scorer(model, tok, jit_compile=jit)\n"
            "    got = list(tm.iter_scored_passwords(logits_fn, tok, cands, batch_size=2, score_batch_fn=s_fn))\n"
            "    assert [p for p, _ in got] == [p for p, _ in ref]\n"
            "    np.testing.assert_allclose([lp for _, lp in got], [lp for _, lp in ref], atol=1e-4, err_msg=f'jit={jit}')\n"
            "    assert all(np.isfinite(lp) for _, lp in got)\n"
            "# Verify sliced ln_f + lm_head path engages and matches full forward logits.\n"
            "pos_fn = ts._build_pos_logits_runner(model)\n"
            "assert pos_fn.uses_sliced_head, 'Expected sliced ln_f+lm_head path'\n"
            "x_chk, _y_chk, _w_chk = tok.encode_batch(['ab', 'abcdefgh'])\n"
            "full_logits = np.asarray(model(x_chk, training=False), dtype=np.float32)\n"
            "for p in (0, 3, cfg.block_size - 1):\n"
            "    for jit in (False, True):\n"
            "        _lf, sf = ts._make_keras_logits_fn(\n"
            "            model, block_size=cfg.block_size, jit_compile=jit, pos_logits_fn=pos_fn\n"
            "        )\n"
            "        np.testing.assert_allclose(\n"
            "            sf(x_chk, p), full_logits[:, p, :], atol=1e-4, err_msg=f'pos={p} jit={jit}'\n"
            "        )\n"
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
            msg=f"GPU batch scorer test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_mirrored_strategy_training_grad_accum_and_resume(self):
        import subprocess

        script = (
            "import io, math, os, sys, tempfile, numpy as np\n"
            "from contextlib import redirect_stdout, redirect_stderr\n"
            "from unittest import mock\n"
            f"sys.path.insert(0, {REPO_ROOT!r})\n"
            "import tensorflow as tf, keras\n"
            "import transformer_model as tm\n"
            "import transformer_train as tt\n"
            "tf.config.set_logical_device_configuration(\n"
            "    tf.config.list_physical_devices('CPU')[0],\n"
            "    [tf.config.LogicalDeviceConfiguration(), tf.config.LogicalDeviceConfiguration()],\n"
            ")\n"
            "strat = tf.distribute.MirroredStrategy(devices=['/CPU:0', '/CPU:1'])\n"
            "cfg = tm.TransformerConfig.from_preset('tiny', max_password_bytes=8, dropout=0.0)\n"
            "tok = tm.ByteTokenizer(max_password_bytes=8)\n"
            "# Matrix: float32 & mixed_bfloat16 x accum in (1, 2) x jit in (False, True).\n"
            "with tempfile.TemporaryDirectory() as tmp:\n"
            "    data_path = os.path.join(tmp, 'words.txt')\n"
            "    with open(data_path, 'w', encoding='utf-8') as f:\n"
            "        for pw in ('a', 'pass', '12345678', 'xy', 'abcd', 'z', 'ijklmnop', 'mn'):\n"
            "            f.write(pw + '\\n')\n"
            "    for pol in ('float32', 'mixed_bfloat16'):\n"
            "        keras.mixed_precision.set_global_policy(pol)\n"
            "        for accum in (1, 2):\n"
            "            for jit in (False, True):\n"
            "                ds = tt._make_tf_dataset(\n"
            "                    [data_path], tok, batch_size=4, shuffle_buffer=0,\n"
            "                    seed=None, truncate=False, encoding='utf-8', cpu_threads=1, prefetch_buffer=1\n"
            "                )\n"
            "                assert ds.options().experimental_distribute.auto_shard_policy == tf.data.experimental.AutoShardPolicy.DATA\n"
            "                with strat.scope():\n"
            "                    m = tm.build_decoder_transformer(cfg)\n"
            "                    tm.compile_transformer(\n"
            "                        m, learning_rate=1e-3, weight_decay=0.01,\n"
            "                        warmup_steps=1, total_steps=8, grad_accum_steps=accum,\n"
            "                        clipnorm=1.0, jit_compile=jit,\n"
            "                    )\n"
            "                    if accum > 1:\n"
            "                        assert type(m.optimizer).__name__ == 'DistributedAdamW'\n"
            "                    else:\n"
            "                        assert type(m.optimizer).__name__ == 'AdamW'\n"
            "                    h = m.fit(ds, epochs=1, steps_per_epoch=4, verbose=0)\n"
            "                    losses = [float(v) for v in h.history['loss']]\n"
            "                    assert all(math.isfinite(v) for v in losses), (pol, accum, jit, losses)\n"
            "                    for v in m.trainable_weights:\n"
            "                        use_wd = m.optimizer._use_weight_decay(v)\n"
            "                        excluded = any(k in v.name for k in ('bias', 'gamma', 'beta', 'embedding'))\n"
            "                        assert use_wd == (not excluded), (v.name, use_wd)\n"
            "                    if accum > 1:\n"
            "                        acc_max = max(float(np.max(np.abs(np.asarray(a)))) for a in m.optimizer._accumulated_gradients)\n"
            "                        assert acc_max == 0.0, (pol, accum, jit, acc_max)\n"
            "                step_ckpt = os.path.join(tmp, f'model_{pol}_{accum}_{int(jit)}.keras')\n"
            "                latest_ckpt = os.path.join(tmp, f'latest_{pol}_{accum}_{int(jit)}.keras')\n"
            "                tt._atomic_save_model_and_latest(m, step_ckpt, latest_ckpt)\n"
            "                with strat.scope():\n"
            "                    reloaded = tm.load_transformer_model(latest_ckpt)\n"
            "                    tm.compile_transformer(\n"
            "                        reloaded, learning_rate=1e-3, weight_decay=0.01,\n"
            "                        warmup_steps=1, total_steps=8, grad_accum_steps=accum,\n"
            "                        clipnorm=1.0, jit_compile=jit,\n"
            "                    )\n"
            "                    h2 = reloaded.fit(ds, epochs=1, steps_per_epoch=2, verbose=0)\n"
            "                    assert all(math.isfinite(float(v)) for v in h2.history['loss']), (pol, accum, jit)\n"
            "    # Numerical parity: MirroredStrategy(2) accum=2 vs OneDeviceStrategy accum=2.\n"
            "    keras.mixed_precision.set_global_policy('float32')\n"
            "    x, y, w = tok.encode_batch(['a', 'pass', '12345678', 'xy', 'abcd', 'z', 'ijklmnop', 'mn'])\n"
            "    init_w = tm.build_decoder_transformer(cfg).get_weights()\n"
            "    with strat.scope():\n"
            "        m_mir = tm.build_decoder_transformer(cfg)\n"
            "        m_mir.set_weights(init_w)\n"
            "        tm.compile_transformer(m_mir, learning_rate=1e-3, weight_decay=0.01, warmup_steps=0, total_steps=4, grad_accum_steps=2, clipnorm=1.0, jit_compile=False)\n"
            "        h_mir = m_mir.fit(x, y, sample_weight=w, epochs=1, batch_size=4, shuffle=False, verbose=0)\n"
            "    with tf.distribute.OneDeviceStrategy('/CPU:0').scope():\n"
            "        m_one = tm.build_decoder_transformer(cfg)\n"
            "        m_one.set_weights(init_w)\n"
            "        tm.compile_transformer(m_one, learning_rate=1e-3, weight_decay=0.01, warmup_steps=0, total_steps=4, grad_accum_steps=2, clipnorm=1.0, jit_compile=False)\n"
            "        assert type(m_one.optimizer).__name__ == 'AdamW'\n"
            "        h_one = m_one.fit(x, y, sample_weight=w, epochs=1, batch_size=4, shuffle=False, verbose=0)\n"
            "    assert abs(float(h_mir.history['loss'][0]) - float(h_one.history['loss'][0])) < 1e-5\n"
            "    for v, wa, wb in zip(m_one.trainable_weights, m_one.get_weights(), m_mir.get_weights()):\n"
            "        df = float(np.max(np.abs(wa - wb)))\n"
            "        tol = 1e-4 if 'key/bias' in v.path else 5e-5\n"
            "        assert df < tol, (v.path, df)\n"
            "    # global_clipnorm explicitly raises NotImplementedError under distributed accum.\n"
            "    with strat.scope():\n"
            "        m_gc = tm.build_decoder_transformer(cfg)\n"
            "        opt_gc = tm._build_distributed_adamw_class()(learning_rate=1e-3, weight_decay=0.01, gradient_accumulation_steps=2, global_clipnorm=1.0)\n"
            "        m_gc.compile(optimizer=opt_gc, loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), jit_compile=False)\n"
            "        try:\n"
            "            m_gc.fit(x, y, sample_weight=w, epochs=1, batch_size=4, verbose=0)\n"
            "            raise AssertionError('Expected NotImplementedError for global_clipnorm')\n"
            "        except NotImplementedError:\n"
            "            pass\n"
            "    # End-to-end transformer_train.train() disables jit_compile for multi-replica strategy.\n"
            "    out_dir = os.path.join(tmp, 'run_out')\n"
            "    args = tt.parse_args([\n"
            "        '-i', data_path, '-o', out_dir, '--preset', 'tiny', '--max-password-bytes', '8',\n"
            "        '-b', '2', '--grad-accum-steps', '2', '-n', '4', '-s', '4',\n"
            "        '--precision', 'fp32', '--cpu-threads', '1', '--shuffle-buffer', '0', '--no-color',\n"
            "    ])\n"
            "    log_buf = io.StringIO()\n"
            "    with mock.patch.object(tm, 'build_strategy', return_value=strat), mock.patch.object(tm, 'configure_runtime', return_value={'policy': 'float32'}):\n"
            "        with redirect_stdout(log_buf), redirect_stderr(io.StringIO()):\n"
            "            tt.train(args)\n"
            "    assert 'Disabling Keras jit_compile for MirroredStrategy' in log_buf.getvalue(), log_buf.getvalue()\n"
            "    assert os.path.isfile(os.path.join(out_dir, 'checkpoints', 'latest.keras'))\n"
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
            msg=f"MirroredStrategy training test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_kv_cache_parity_aligned_vocab_and_steps_per_exec(self):
        import subprocess

        script = (
            "import io, math, os, sys, tempfile, numpy as np\n"
            "from contextlib import redirect_stdout, redirect_stderr\n"
            "from unittest import mock\n"
            f"sys.path.insert(0, {REPO_ROOT!r})\n"
            "import tensorflow as tf, keras\n"
            "import transformer_model as tm\n"
            "import transformer_train as tt\n"
            "import transformer_sample as ts\n"
            "# 1) Aligned vocab (264) + KV-cache parity across float32, mixed_bfloat16, mixed_float16.\n"
            "tok = tm.ByteTokenizer(max_password_bytes=8)\n"
            "for pol in ('float32', 'mixed_bfloat16', 'mixed_float16'):\n"
            "    keras.utils.set_random_seed(0)\n"
            "    keras.mixed_precision.set_global_policy(pol)\n"
            "    cfg = tm.TransformerConfig.from_preset('tiny', max_password_bytes=8, vocab_align=8)\n"
            "    assert cfg.vocab_size == 264\n"
            "    m = tm.build_decoder_transformer(cfg)\n"
            "    assert m.count_params() == tm.estimate_param_count(cfg)\n"
            "    logits_fn, _step_fn = ts._make_keras_logits_fn(m, block_size=cfg.block_size, jit_compile=False)\n"
            "    for prefix in ('', 'ab'):\n"
            "        for jit in (False, True):\n"
            "            kv_g = ts._make_keras_kv_batch_sampler(\n"
            "                m, tok, temperature=0.0, top_k=None, top_p=None,\n"
            "                prefix=prefix, min_bytes=3, jit_compile=jit,\n"
            "            )\n"
            "            assert kv_g is not None and getattr(kv_g, 'uses_kv_cache', False)\n"
            "            ref_g = tm.sample_passwords(\n"
            "                logits_fn, tok, num_samples=4, batch_size=2, temperature=0.0,\n"
            "                prefix=prefix, min_bytes=3, strict_utf8=False,\n"
            "            )\n"
            "            got_g = tm.sample_passwords(\n"
            "                logits_fn, tok, num_samples=4, batch_size=2, temperature=0.0,\n"
            "                prefix=prefix, min_bytes=3, strict_utf8=False, sample_batch_fn=kv_g,\n"
            "            )\n"
            "            assert got_g == ref_g, (pol, prefix, jit, got_g, ref_g)\n"
            "    # Stochastic top_k + top_p reproducibility & zero padded token IDs >= 259 emitted.\n"
            "    kv_s = ts._make_keras_kv_batch_sampler(\n"
            "        m, tok, temperature=0.9, top_k=16, top_p=0.95,\n"
            "        prefix='p', min_bytes=2, jit_compile=True,\n"
            "    )\n"
            "    seqs, lens = kv_s(6, (17, 29))\n"
            "    assert seqs.shape == (6, cfg.block_size) and int(np.max(seqs)) < 259, int(np.max(seqs))\n"
            "    seqs2, lens2 = kv_s(6, (17, 29))\n"
            "    np.testing.assert_array_equal(seqs, seqs2)\n"
            "    np.testing.assert_array_equal(lens, lens2)\n"
            "    # Scorer matches NumPy reference on padded vocab_size=264.\n"
            "    cands = ['a', 'pass', 'abcdefgh']\n"
            "    s_fn = ts._make_keras_batch_scorer(m, tok, jit_compile=False)\n"
            "    sc_gpu = list(tm.iter_scored_passwords(logits_fn, tok, cands, batch_size=2, score_batch_fn=s_fn))\n"
            "    sc_ref = tm.score_passwords(logits_fn, tok, cands, batch_size=3)\n"
            "    np.testing.assert_allclose([lp for _, lp in sc_gpu], [lp for _, lp in sc_ref], atol=1e-3, err_msg=pol)\n"
            "# 2) Verify micro and mini presets build, fit, save, reload, and match exact param counts.\n"
            "keras.mixed_precision.set_global_policy('float32')\n"
            "x_b, y_b, w_b = tok.encode_batch(['pass', 'word', '1234', 'test'])\n"
            "with tempfile.TemporaryDirectory() as tmp:\n"
            "    for p_name in ('micro', 'mini'):\n"
            "        pc = tm.TransformerConfig.from_preset(p_name, max_password_bytes=8, vocab_align=8)\n"
            "        pm = tm.build_decoder_transformer(pc)\n"
            "        assert pm.count_params() == tm.estimate_param_count(pc)\n"
            "        tm.compile_transformer(pm, learning_rate=1e-3, warmup_steps=1, total_steps=4, jit_compile=False, steps_per_execution=2)\n"
            "        ph = pm.fit(x_b, y_b, sample_weight=w_b, epochs=1, batch_size=2, verbose=0)\n"
            "        assert math.isfinite(float(ph.history['loss'][-1]))\n"
            "        pp = os.path.join(tmp, f'{p_name}.keras')\n"
            "        pm.save(pp)\n"
            "        pr = tm.load_transformer_model(pp)\n"
            "        pkv = ts._make_keras_kv_batch_sampler(pr, tok, temperature=0.0, top_k=None, top_p=None, prefix='', min_bytes=1, jit_compile=False)\n"
            "        assert pkv is not None\n"
            "        p_out = tm.sample_passwords(lambda z: pr(z, training=False), tok, num_samples=2, batch_size=2, temperature=0.0, strict_utf8=False, sample_batch_fn=pkv)\n"
            "        assert len(p_out) == 2\n"
            "    # 3) Real tf.data CRLF boundary test (max_bytes=12 line with trailing '\\r' survives!).\n"
            "    crlf_path = os.path.join(tmp, 'crlf.txt')\n"
            "    with open(crlf_path, 'wb') as f:\n"
            "        f.write(b'\\r\\n123456789012\\r\\n\\r\\n1234567890123\\r\\nab\\r\\n')\n"
            "    tok12 = tm.ByteTokenizer(max_password_bytes=12)\n"
            "    ds_crlf = tt._make_tf_dataset([crlf_path], tok12, batch_size=2, shuffle_buffer=0, seed=None, truncate=False, encoding='utf-8', cpu_threads=1, prefetch_buffer=0)\n"
            "    got_x, got_y, got_w = next(iter(ds_crlf))\n"
            "    ref_x, ref_y, ref_w = tok12.encode_batch(['123456789012', 'ab'])\n"
            "    np.testing.assert_array_equal(got_x.numpy(), ref_x)\n"
            "    np.testing.assert_array_equal(got_y.numpy(), ref_y)\n"
            "    np.testing.assert_array_equal(got_w.numpy(), ref_w)\n"
            "    # 4) steps_per_execution=4 with save_every=5 and steps=10 saves mid-run & final checkpoint.\n"
            "    out_dir = os.path.join(tmp, 'spe_run')\n"
            "    args = tt.parse_args([\n"
            "        '-i', crlf_path, '-o', out_dir, '--preset', 'tiny', '--max-password-bytes', '12',\n"
            "        '-b', '2', '-n', '10', '-s', '5', '--steps-per-execution', '4',\n"
            "        '--strategy', 'cpu', '--precision', 'fp32', '--no-xla', '--cpu-threads', '1', '--shuffle-buffer', '0', '--no-color',\n"
            "    ])\n"
            "    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):\n"
            "        tt.train(args)\n"
            "    ckpts = sorted(os.listdir(os.path.join(out_dir, 'checkpoints')))\n"
            "    assert 'model_6.keras' in ckpts and 'model_10.keras' in ckpts and 'latest.keras' in ckpts, ckpts\n"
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
            msg=f"KV cache / aligned vocab / steps_per_execution test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
