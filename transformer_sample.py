"""Generate, score, or ordered-enumerate passwords with a Keras 3 Byte-Transformer.

Modes:
1. Default sampling: autoregressive generation with temperature / top-k / top-p / prefix.
2. Exact probability scoring (``--score-file``): outputs ``<log_prob>\\t<password>`` sorted desc.
3. Ordered beam enumeration (``--enumerate``): outputs highest-probability candidates first.
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Callable, List, Optional, Sequence

import numpy as np

import console
import transformer_model as tm


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample, score, or ordered-enumerate passwords with a Keras 3 Byte-Transformer."
    )
    io_group = parser.add_argument_group("input / output")
    io_group.add_argument(
        "-m", "--model", required=True,
        help="Path to a trained .keras model file.",
    )
    io_group.add_argument(
        "-c", "--config", default=None,
        help="Optional path to transformer_config.json (auto-detected next to model dir if omitted).",
    )
    io_group.add_argument(
        "-o", "--output", default="gen_passwords.txt",
        help="Output file path (default: gen_passwords.txt).",
    )
    io_group.add_argument(
        "--append", action="store_true",
        help="Append to --output instead of overwriting.",
    )

    gen_group = parser.add_argument_group("generation / scoring")
    gen_group.add_argument("-n", "--num-samples", type=int, default=100000, dest="num_samples")
    gen_group.add_argument("-b", "--batch-size", type=int, default=512, dest="batch_size")
    gen_group.add_argument("--temperature", type=float, default=1.0)
    gen_group.add_argument("--top-k", type=int, default=None, dest="top_k")
    gen_group.add_argument("--top-p", type=float, default=None, dest="top_p")
    gen_group.add_argument("--prefix", default="", help="Optional conditioning prefix string.")
    gen_group.add_argument("--min-bytes", type=int, default=1, dest="min_bytes")
    gen_group.add_argument("--allow-invalid-utf8", action="store_true", dest="allow_invalid_utf8")
    gen_group.add_argument("--seed", type=int, default=None)
    gen_group.add_argument(
        "--score-file", default=None, dest="score_file",
        help="Score every password in this file by exact log P(password), sorted descending.",
    )
    gen_group.add_argument(
        "--enumerate", action="store_true", dest="do_enumerate",
        help="Run beam-search ordered enumeration (highest probability first).",
    )
    gen_group.add_argument("--beam-width", type=int, default=256, dest="beam_width")

    rt_group = parser.add_argument_group("runtime")
    rt_group.add_argument("--precision", choices=tm.VALID_PRECISIONS, default="auto")
    rt_group.add_argument("--no-flash-attention", action="store_true", dest="no_flash_attention")
    rt_group.add_argument("--no-xla", action="store_true", dest="no_xla")

    console.add_log_args(parser)

    args = parser.parse_args(argv)
    if args.score_file and args.do_enumerate:
        parser.error("Use either --score-file or --enumerate, not both.")
    if not os.path.isfile(args.model):
        parser.error(f"Model file not found: {args.model}")
    if args.score_file and not os.path.isfile(args.score_file):
        parser.error(f"Score file not found: {args.score_file}")
    if args.num_samples < 0:
        parser.error("--num-samples must be >= 0.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        parser.error("--temperature must be finite and >= 0.")
    if args.top_k is not None and args.top_k <= 0:
        parser.error("--top-k must be >= 1.")
    if args.top_p is not None and (not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0)):
        parser.error("--top-p must be in (0, 1].")
    if args.beam_width <= 0:
        parser.error("--beam-width must be positive.")
    if args.min_bytes < 0:
        parser.error("--min-bytes must be >= 0.")
    return args


def _resolve_config_path(model_path: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    model_dir = os.path.dirname(os.path.abspath(model_path))
    for candidate in (
        os.path.join(model_dir, "transformer_config.json"),
        os.path.join(os.path.dirname(model_dir), "transformer_config.json"),
    ):
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not locate transformer_config.json next to model; pass --config explicitly."
    )


def _write_lines(path: str, lines: Sequence[str], append: bool = False) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def _make_keras_logits_fn(model, jit_compile: bool = True) -> Callable[[np.ndarray], np.ndarray]:
    import tensorflow as tf

    @tf.function(jit_compile=bool(jit_compile))
    def _forward(tokens):
        return model(tokens, training=False)

    def _predict(tokens_np: np.ndarray) -> np.ndarray:
        return np.asarray(_forward(tf.convert_to_tensor(tokens_np, dtype=tf.int32)))

    return _predict


def run(args: argparse.Namespace) -> None:
    cfg_path = _resolve_config_path(args.model, args.config)
    config = tm.TransformerConfig.load_json(cfg_path)
    tokenizer = tm.ByteTokenizer(
        max_password_bytes=config.max_password_bytes,
        pad_id=config.pad_id,
        bos_id=config.bos_id,
        eos_id=config.eos_id,
    )

    console.get_logger().banner(
        "PassGAN Keras 3 Byte-Transformer Inference",
        f"model={args.model} | max_bytes={config.max_password_bytes} | "
        f"batch={args.batch_size} | out={args.output}",
    )
    tm.configure_runtime(
        precision=args.precision,
        flash_attention=not args.no_flash_attention,
        xla_jit=not args.no_xla,
    )
    model = tm.load_transformer_model(args.model)
    logits_fn = _make_keras_logits_fn(model, jit_compile=not args.no_xla)

    if args.score_file:
        candidates = list(tm.iter_password_lines([args.score_file]))
        console.task(f"Scoring {len(candidates):,} candidates by exact log P...", component="score")
        scored = tm.score_passwords(
            logits_fn, tokenizer, candidates, batch_size=args.batch_size
        )
        scored.sort(key=lambda item: item[1], reverse=True)
        _write_lines(args.output, [f"{lp:.6f}\t{pw}" for pw, lp in scored], append=args.append)
        console.ok(f"Wrote {len(scored):,} scored passwords to {args.output}", component="score")
        return

    if args.do_enumerate:
        console.task(
            f"Enumerating top {args.num_samples:,} passwords (beam_width={args.beam_width})...",
            component="enum",
        )
        enum_results = tm.enumerate_top_k(
            logits_fn,
            tokenizer,
            max_candidates=args.num_samples,
            beam_width=args.beam_width,
            prefix=args.prefix,
            min_bytes=args.min_bytes,
            strict_utf8=not args.allow_invalid_utf8,
        )
        _write_lines(
            args.output,
            [f"{lp:.6f}\t{pw}" for pw, lp in enum_results],
            append=args.append,
        )
        console.ok(f"Wrote {len(enum_results):,} ordered candidates to {args.output}", component="enum")
        return

    reporter = console.ProgressReporter(
        label="Sampling", total=args.num_samples, unit="pw", interval_seconds=1.0, component="sample"
    )
    samples: List[str] = tm.sample_passwords(
        logits_fn,
        tokenizer,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        prefix=args.prefix,
        min_bytes=args.min_bytes,
        strict_utf8=not args.allow_invalid_utf8,
        seed=args.seed,
        progress_cb=lambda done, _total: reporter.maybe_report(done),
    )
    _write_lines(args.output, samples, append=args.append)
    console.ok(f"Wrote {len(samples):,} sampled passwords to {args.output}", component="sample")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    console.configure_from_args(args)
    try:
        run(args)
    finally:
        console.close_logger()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
