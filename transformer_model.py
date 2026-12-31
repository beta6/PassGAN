"""Keras 3 / TensorFlow 2.22+ byte-level decoder-only Transformer for PassGAN.

Compatible with Python 3.11-3.14 and modern TensorFlow 2.x (native eager/graph mode).
Never calls ``tf.compat.v1.disable_v2_behavior()``, leaving the legacy PassGAN
WGAN-GP model (``models.py``) and its pretrained checkpoints completely intact.

Key advantages over the legacy 1D ResNet WGAN-GP:
- Single cross-entropy forward/backward step per batch (no critic loop or double-backprop).
- Native ``tf.distribute.MirroredStrategy`` / ``MultiWorkerMirroredStrategy`` scaling.
- Mixed precision (``mixed_bfloat16`` / ``mixed_float16``), Flash Attention, and XLA support.
- Exact sequence log-probabilities enabling ordered (highest-probability-first) enumeration.
- Zero ``<unk>`` tokens via raw UTF-8 byte tokenization (``vocab_size=259``).
"""

from __future__ import annotations

import dataclasses
import heapq
import json
import math
import os
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

import console

# Special tokens appended directly after the 256 raw byte values (0..255).
BYTE_VOCAB_SIZE = 256
PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
DEFAULT_VOCAB_SIZE = 259

VALID_ACTIVATIONS = ("gelu", "silu", "relu")
VALID_PRECISIONS = ("auto", "bf16", "fp16", "fp32")
VALID_STRATEGIES = ("auto", "gpu", "cpu", "mirrored", "multi-worker")

# Presets tuned to match DISTRIBUTED_MODELS.md recommendations.
MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "tiny": {
        "n_layers": 2,
        "d_model": 128,
        "n_heads": 4,
        "ff_dim": 512,
        "max_password_bytes": 32,
        "dropout": 0.0,
    },
    "small": {  # ~25.5M params — sweet spot for 1x 8 GB GPU (e.g., RTX 4060)
        "n_layers": 8,
        "d_model": 512,
        "n_heads": 8,
        "ff_dim": 2048,
        "max_password_bytes": 64,
        "dropout": 0.0,
    },
    "medium": {  # ~85.5M params — compute-bound sweet spot for 2x-4x GPUs
        "n_layers": 12,
        "d_model": 768,
        "n_heads": 12,
        "ff_dim": 3072,
        "max_password_bytes": 64,
        "dropout": 0.0,
    },
    "large": {  # ~202M params — 4x-8x NVLink GPUs
        "n_layers": 16,
        "d_model": 1024,
        "n_heads": 16,
        "ff_dim": 4096,
        "max_password_bytes": 64,
        "dropout": 0.0,
    },
}


@dataclasses.dataclass(frozen=True)
class TransformerConfig:
    """Architecture hyperparameters for the byte-level decoder-only Transformer."""

    vocab_size: int = DEFAULT_VOCAB_SIZE
    max_password_bytes: int = 64
    n_layers: int = 8
    d_model: int = 512
    n_heads: int = 8
    ff_dim: int = 2048
    dropout: float = 0.0
    activation: str = "gelu"
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID

    @property
    def block_size(self) -> int:
        """Model input sequence length (``BOS`` + up to ``max_password_bytes``)."""
        return self.max_password_bytes + 1

    @property
    def full_seq_len(self) -> int:
        """Unshifted token sequence length (``BOS`` + bytes + ``EOS``)."""
        return self.max_password_bytes + 2

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransformerConfig":
        allowed = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in allowed}
        cfg = cls(**filtered)
        validate_transformer_config(cfg)
        return cfg

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "TransformerConfig":
        if preset not in MODEL_PRESETS:
            raise ValueError(
                f"Unknown preset {preset!r}; expected one of {tuple(MODEL_PRESETS)}."
            )
        merged = dict(MODEL_PRESETS[preset])
        merged.update({k: v for k, v in overrides.items() if v is not None})
        cfg = cls(**merged)
        validate_transformer_config(cfg)
        return cfg

    def save_json(self, path: str) -> str:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
        return path

    @classmethod
    def load_json(cls, path: str) -> "TransformerConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {path!r}.")
        return cls.from_dict(data)


def validate_transformer_config(config: TransformerConfig) -> None:
    """Validate architecture hyperparameters, raising ``ValueError`` on bad settings."""
    if config.vocab_size < 4:
        raise ValueError(f"vocab_size must be >= 4 (got {config.vocab_size}).")
    if config.max_password_bytes <= 0:
        raise ValueError(
            f"max_password_bytes must be positive (got {config.max_password_bytes})."
        )
    if config.n_layers <= 0:
        raise ValueError(f"n_layers must be positive (got {config.n_layers}).")
    if config.d_model <= 0:
        raise ValueError(f"d_model must be positive (got {config.d_model}).")
    if config.n_heads <= 0:
        raise ValueError(f"n_heads must be positive (got {config.n_heads}).")
    if config.d_model % config.n_heads != 0:
        raise ValueError(
            f"d_model ({config.d_model}) must be divisible by n_heads ({config.n_heads})."
        )
    if config.ff_dim <= 0:
        raise ValueError(f"ff_dim must be positive (got {config.ff_dim}).")
    if not math.isfinite(config.dropout) or not (0.0 <= config.dropout < 1.0):
        raise ValueError(f"dropout must be in [0, 1) (got {config.dropout}).")
    if config.activation not in VALID_ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {VALID_ACTIVATIONS} (got {config.activation!r})."
        )
    specials = (config.pad_id, config.bos_id, config.eos_id)
    if len(set(specials)) != 3:
        raise ValueError(f"pad_id, bos_id, and eos_id must be distinct (got {specials}).")
    for name, tok in (("pad_id", config.pad_id), ("bos_id", config.bos_id), ("eos_id", config.eos_id)):
        if not (0 <= tok < config.vocab_size):
            raise ValueError(f"{name} ({tok}) out of range [0, {config.vocab_size}).")


def estimate_param_count(config: TransformerConfig) -> int:
    """Compute exact trainable parameter count for ``config`` without importing Keras."""
    validate_transformer_config(config)
    d = config.d_model
    ff = config.ff_dim
    v = config.vocab_size
    pos = config.block_size

    tok_emb = v * d
    pos_emb = pos * d
    # Per block: 2x LayerNorm (2*d each) + MHA (Q, K, V, O with bias) + 2-layer FFN with bias.
    per_block_ln = 4 * d
    per_block_mha = 4 * (d * d + d)
    per_block_ffn = (d * ff + ff) + (ff * d + d)
    final_ln = 2 * d
    lm_head = d * v  # use_bias=False, kept in float32 for numerical stability
    return tok_emb + pos_emb + config.n_layers * (per_block_ln + per_block_mha + per_block_ffn) + final_ln + lm_head


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer with ``PAD``, ``BOS``, and ``EOS`` tokens.

    Raw byte values occupy ``0..255``, so arbitrary ASCII, symbols, spaces, and
    Unicode passwords encode cleanly with zero ``<unk>`` tokens.
    """

    def __init__(
        self,
        max_password_bytes: int = 64,
        pad_id: int = PAD_ID,
        bos_id: int = BOS_ID,
        eos_id: int = EOS_ID,
    ):
        if max_password_bytes <= 0:
            raise ValueError(f"max_password_bytes must be positive (got {max_password_bytes}).")
        if len({pad_id, bos_id, eos_id}) != 3:
            raise ValueError("Special token IDs must be distinct.")
        self.max_password_bytes = max_password_bytes
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.vocab_size = max(BYTE_VOCAB_SIZE, pad_id + 1, bos_id + 1, eos_id + 1)

    @property
    def block_size(self) -> int:
        return self.max_password_bytes + 1

    @property
    def full_seq_len(self) -> int:
        return self.max_password_bytes + 2

    def encode_password(self, password: str, truncate: bool = False) -> Optional[List[int]]:
        """Encode ``password`` as ``[BOS, byte_0, ..., EOS]`` (returns ``None`` if too long)."""
        raw = password.encode("utf-8")
        if len(raw) > self.max_password_bytes:
            if not truncate:
                return None
            raw = raw[: self.max_password_bytes]
        return [self.bos_id, *raw, self.eos_id]

    def encode_prefix(self, prefix: str) -> List[int]:
        """Encode a conditioning prefix as ``[BOS, byte_0, ...]`` (no ``EOS``)."""
        raw = prefix.encode("utf-8")
        if len(raw) >= self.block_size:
            raise ValueError(
                f"Prefix ({len(raw)} bytes) must be shorter than block_size ({self.block_size})."
            )
        return [self.bos_id, *raw]

    def decode_tokens(
        self, token_ids: Sequence[int], strict_utf8: bool = True
    ) -> Optional[str]:
        """Decode token IDs up to the first ``EOS``, skipping ``BOS`` and ``PAD``."""
        buf = bytearray()
        for raw_tid in token_ids:
            tid = int(raw_tid)
            if tid == self.eos_id:
                break
            if tid == self.bos_id or tid == self.pad_id:
                continue
            if 0 <= tid < BYTE_VOCAB_SIZE:
                buf.append(tid)
        if strict_utf8:
            try:
                return buf.decode("utf-8")
            except UnicodeDecodeError:
                return None
        return buf.decode("utf-8", errors="replace")

    def encode_batch(
        self, passwords: Sequence[str], truncate: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode a batch into right-padded ``(x, y, sample_weight)`` arrays.

        - ``x``: ``[B, block_size]`` ``int32`` causal inputs starting with ``BOS``
        - ``y``: ``[B, block_size]`` ``int32`` shifted targets ending with ``EOS``/``PAD``
        - ``sample_weight``: ``[B, block_size]`` ``float32`` mask (``1.0`` non-pad, ``0.0`` pad)
        """
        rows: List[List[int]] = []
        for pw in passwords:
            encoded = self.encode_password(pw, truncate=truncate)
            if encoded is not None:
                rows.append(encoded)
        if not rows:
            raise ValueError("No passwords in batch fit within max_password_bytes.")

        bsz = len(rows)
        seq = self.block_size
        x = np.full((bsz, seq), self.pad_id, dtype=np.int32)
        y = np.full((bsz, seq), self.pad_id, dtype=np.int32)
        weights = np.zeros((bsz, seq), dtype=np.float32)

        for i, tok in enumerate(rows):
            n = len(tok) - 1
            x[i, :n] = tok[:-1]
            y[i, :n] = tok[1:]
            weights[i, :n] = 1.0
        return x, y, weights


def iter_password_lines(
    paths: Sequence[str],
    encoding: str = "utf-8",
    strip_newline_only: bool = True,
) -> Iterator[str]:
    """Stream non-empty password lines from one or more files without loading them into RAM."""
    if not paths:
        raise ValueError("paths must contain at least one file path.")
    for path in paths:
        with open(path, "r", encoding=encoding, errors="ignore") as f:
            for line in f:
                pw = line.rstrip("\r\n") if strip_newline_only else line.strip()
                if pw:
                    yield pw


def iter_password_batches(
    paths: Sequence[str],
    tokenizer: ByteTokenizer,
    batch_size: int,
    shuffle_buffer: int = 0,
    seed: Optional[int] = None,
    truncate: bool = False,
    drop_remainder: bool = False,
    encoding: str = "utf-8",
    repeat: bool = False,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield streaming ``(x, y, sample_weight)`` batches with bounded-RAM reservoir shuffling."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive (got {batch_size}).")
    if shuffle_buffer < 0:
        raise ValueError(f"shuffle_buffer must be >= 0 (got {shuffle_buffer}).")

    rng = np.random.default_rng(seed)

    def _single_pass() -> Iterator[str]:
        if shuffle_buffer <= 1:
            for pw in iter_password_lines(paths, encoding=encoding):
                if truncate or len(pw.encode("utf-8")) <= tokenizer.max_password_bytes:
                    yield pw
            return

        buf: List[str] = []
        for pw in iter_password_lines(paths, encoding=encoding):
            if not truncate and len(pw.encode("utf-8")) > tokenizer.max_password_bytes:
                continue
            if len(buf) < shuffle_buffer:
                buf.append(pw)
            else:
                idx = int(rng.integers(0, len(buf)))
                yield buf[idx]
                buf[idx] = pw
        if buf:
            order = rng.permutation(len(buf))
            for idx in order:
                yield buf[int(idx)]

    while True:
        batch: List[str] = []
        emitted_any = False
        for pw in _single_pass():
            batch.append(pw)
            if len(batch) == batch_size:
                emitted_any = True
                yield tokenizer.encode_batch(batch, truncate=truncate)
                batch = []
        if batch and not drop_remainder:
            emitted_any = True
            yield tokenizer.encode_batch(batch, truncate=truncate)
        if not repeat or not emitted_any:
            break


def compute_warmup_cosine_lr(
    step: int,
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Pure-Python reference for linear warmup + cosine learning-rate decay."""
    if peak_lr <= 0.0:
        raise ValueError(f"peak_lr must be > 0 (got {peak_lr}).")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0 (got {warmup_steps}).")
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0 (got {total_steps}).")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1] (got {min_lr_ratio}).")

    s = float(max(0, step))
    min_lr = peak_lr * min_lr_ratio
    if warmup_steps > 0 and s < warmup_steps:
        return peak_lr * (s + 1.0) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return peak_lr
    progress = min(1.0, (s - warmup_steps) / float(total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def _apply_top_k_top_p(
    logits: np.ndarray,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> np.ndarray:
    """Filter 1D logits vector in-place copy using top-k and/or nucleus (top-p) sampling."""
    out = logits.astype(np.float64, copy=True)
    vocab = out.shape[0]

    if top_k is not None and 0 < top_k < vocab:
        kth_val = np.partition(out, vocab - top_k)[vocab - top_k]
        out[out < kth_val] = -np.inf

    if top_p is not None and 0.0 < top_p < 1.0:
        order = np.argsort(out)[::-1]
        sorted_logits = out[order]
        finite_mask = np.isfinite(sorted_logits)
        if np.any(finite_mask):
            probs = np.exp(_log_softmax(sorted_logits))
            cum_probs = np.cumsum(probs)
            # Keep the first token that pushes cumulative probability past top_p.
            drop = cum_probs > top_p
            drop[1:] = drop[:-1].copy()
            drop[0] = False
            out[order[drop]] = -np.inf
    return out


def sample_passwords(
    next_logits_fn: Callable[[np.ndarray], np.ndarray],
    tokenizer: ByteTokenizer,
    num_samples: int,
    batch_size: int = 256,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    prefix: str = "",
    min_bytes: int = 1,
    strict_utf8: bool = True,
    seed: Optional[int] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[str]:
    """Generate passwords autoregressively using a batched ``next_logits_fn``.

    ``next_logits_fn`` accepts padded ``int32`` tokens of shape ``[B, block_size]``
    and returns logits of shape ``[B, block_size, vocab_size]`` (or ``[B, vocab_size]``
    for convenience). Padding to ``block_size`` prevents XLA retracing per step.
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0 (got {num_samples}).")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive (got {batch_size}).")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and >= 0 (got {temperature}).")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be >= 1 or None (got {top_k}).")
    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1] or None (got {top_p}).")
    if min_bytes < 0:
        raise ValueError(f"min_bytes must be >= 0 (got {min_bytes}).")

    if num_samples == 0:
        return []

    rng = np.random.default_rng(seed)
    prefix_tokens = tokenizer.encode_prefix(prefix)
    prefix_len = len(prefix_tokens)
    block_size = tokenizer.block_size
    results: List[str] = []
    empty_batches = 0
    max_empty_batches = 16

    while len(results) < num_samples:
        cur_bsz = min(batch_size, max(1, num_samples - len(results)))
        prev_len = len(results)
        seqs = np.full((cur_bsz, block_size), tokenizer.pad_id, dtype=np.int32)
        seqs[:, :prefix_len] = prefix_tokens
        finished = np.zeros(cur_bsz, dtype=bool)
        generated_lens = np.full(cur_bsz, prefix_len, dtype=np.int32)

        for pos in range(prefix_len, block_size):
            # Query logits at token index (pos - 1) using a fixed block_size window.
            raw_logits = np.asarray(next_logits_fn(seqs), dtype=np.float64)
            step_logits = raw_logits[:, pos - 1, :] if raw_logits.ndim == 3 else raw_logits

            # Never emit PAD or BOS; disallow EOS before min_bytes generated.
            step_logits = step_logits.copy()
            if tokenizer.pad_id < step_logits.shape[1]:
                step_logits[:, tokenizer.pad_id] = -np.inf
            if tokenizer.bos_id < step_logits.shape[1]:
                step_logits[:, tokenizer.bos_id] = -np.inf
            num_generated = pos - 1  # excludes BOS
            if num_generated < min_bytes and tokenizer.eos_id < step_logits.shape[1]:
                step_logits[:, tokenizer.eos_id] = -np.inf

            for row in range(cur_bsz):
                if finished[row]:
                    continue
                row_logits = step_logits[row]
                if temperature == 0.0:
                    next_tok = int(np.argmax(row_logits))
                else:
                    scaled = row_logits / temperature
                    filtered = _apply_top_k_top_p(scaled, top_k=top_k, top_p=top_p)
                    probs = np.exp(_log_softmax(filtered))
                    prob_sum = float(np.sum(probs))
                    if not math.isfinite(prob_sum) or prob_sum <= 0.0:
                        next_tok = tokenizer.eos_id
                    else:
                        probs /= prob_sum
                        next_tok = int(rng.choice(len(probs), p=probs))

                if next_tok == tokenizer.eos_id:
                    finished[row] = True
                else:
                    seqs[row, pos] = next_tok
                    generated_lens[row] = pos + 1

            if bool(np.all(finished)):
                break

        for row in range(cur_bsz):
            decoded = tokenizer.decode_tokens(
                seqs[row, : int(generated_lens[row])].tolist(),
                strict_utf8=strict_utf8,
            )
            if decoded is not None and (decoded or min_bytes == 0):
                results.append(decoded)
                if len(results) >= num_samples:
                    break

        if len(results) == prev_len:
            empty_batches += 1
            if empty_batches >= max_empty_batches:
                raise RuntimeError(
                    "Sampling produced no valid UTF-8 candidates across "
                    f"{max_empty_batches} consecutive batches (pass --allow-invalid-utf8 "
                    "or check model training/temperature)."
                )
        else:
            empty_batches = 0

        if progress_cb is not None:
            progress_cb(len(results), num_samples)

    return results[:num_samples]


def score_passwords(
    next_logits_fn: Callable[[np.ndarray], np.ndarray],
    tokenizer: ByteTokenizer,
    passwords: Sequence[str],
    batch_size: int = 256,
    truncate: bool = False,
) -> List[Tuple[str, float]]:
    """Compute exact natural-log probabilities ``log P(password)`` for every candidate."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive (got {batch_size}).")
    scored: List[Tuple[str, float]] = []

    valid: List[str] = []
    for pw in passwords:
        if truncate or len(pw.encode("utf-8")) <= tokenizer.max_password_bytes:
            valid.append(pw)

    for start in range(0, len(valid), batch_size):
        chunk = valid[start : start + batch_size]
        x, y, weights = tokenizer.encode_batch(chunk, truncate=truncate)
        logits = np.asarray(next_logits_fn(x), dtype=np.float64).copy()
        if tokenizer.pad_id < logits.shape[2]:
            logits[:, :, tokenizer.pad_id] = -np.inf
        if tokenizer.bos_id < logits.shape[2]:
            logits[:, :, tokenizer.bos_id] = -np.inf
        log_probs = _log_softmax(logits)
        for i, pw in enumerate(chunk):
            valid_len = int(np.sum(weights[i]))
            row_lp = float(np.sum(log_probs[i, np.arange(valid_len), y[i, :valid_len]]))
            scored.append((pw, row_lp))
    return scored


def enumerate_top_k(
    next_logits_fn: Callable[[np.ndarray], np.ndarray],
    tokenizer: ByteTokenizer,
    max_candidates: int,
    beam_width: int = 256,
    prefix: str = "",
    min_bytes: int = 1,
    strict_utf8: bool = True,
) -> List[Tuple[str, float]]:
    """Beam-search ordered enumeration returning candidates sorted by descending ``log P``."""
    if max_candidates <= 0:
        raise ValueError(f"max_candidates must be positive (got {max_candidates}).")
    if beam_width <= 0:
        raise ValueError(f"beam_width must be positive (got {beam_width}).")
    if min_bytes < 0:
        raise ValueError(f"min_bytes must be >= 0 (got {min_bytes}).")

    prefix_tokens = tuple(tokenizer.encode_prefix(prefix))
    block_size = tokenizer.block_size
    active: List[Tuple[float, Tuple[int, ...]]] = [(0.0, prefix_tokens)]
    completed_heap: List[Tuple[float, str]] = []
    seen_completed: set[str] = set()

    for pos in range(len(prefix_tokens), block_size + 1):
        if not active:
            break
        batch = np.full((len(active), block_size), tokenizer.pad_id, dtype=np.int32)
        for i, (_lp, toks) in enumerate(active):
            batch[i, : len(toks)] = toks

        raw_logits = np.asarray(next_logits_fn(batch), dtype=np.float64)
        step_logits = raw_logits[:, pos - 1, :] if raw_logits.ndim == 3 else raw_logits
        step_logits = step_logits.copy()
        if tokenizer.pad_id < step_logits.shape[1]:
            step_logits[:, tokenizer.pad_id] = -np.inf
        if tokenizer.bos_id < step_logits.shape[1]:
            step_logits[:, tokenizer.bos_id] = -np.inf
        num_generated = pos - 1

        # Keep EOS mass in log_softmax so enumerated scores match exact score_passwords().
        log_probs = _log_softmax(step_logits)
        next_active: List[Tuple[float, Tuple[int, ...]]] = []

        for i, (base_lp, toks) in enumerate(active):
            row_lp = log_probs[i]
            # At max_password_bytes only EOS can close the hypothesis with exact probability.
            if pos == block_size:
                top_indices = [tokenizer.eos_id] if tokenizer.eos_id < len(row_lp) else []
            else:
                k = min(len(row_lp), max(beam_width, 16))
                top_indices = np.argpartition(row_lp, len(row_lp) - k)[-k:]
            for tid in top_indices:
                t_int = int(tid)
                cand_lp = base_lp + float(row_lp[t_int])
                if not math.isfinite(cand_lp):
                    continue
                if t_int == tokenizer.eos_id:
                    if num_generated < min_bytes:
                        continue
                    decoded = tokenizer.decode_tokens(toks, strict_utf8=strict_utf8)
                    if decoded is not None and (decoded or min_bytes == 0) and decoded not in seen_completed:
                        seen_completed.add(decoded)
                        if len(completed_heap) < max_candidates:
                            heapq.heappush(completed_heap, (cand_lp, decoded))
                        elif cand_lp > completed_heap[0][0]:
                            heapq.heapreplace(completed_heap, (cand_lp, decoded))
                elif pos < block_size:
                    next_active.append((cand_lp, (*toks, t_int)))

        next_active.sort(key=lambda item: item[0], reverse=True)
        active = next_active[:beam_width]

    return [(pw, lp) for lp, pw in sorted(completed_heap, key=lambda item: item[0], reverse=True)]


def _import_keras_and_tf():
    import tensorflow as tf
    import keras

    return keras, tf


def configure_runtime(
    precision: str = "auto",
    flash_attention: bool = True,
    xla_jit: bool = False,
    cpu_threads: Optional[int] = None,
    inter_op_threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Configure Keras 3 / TensorFlow 2.22+ threading, mixed precision, Flash Attention, and XLA."""
    if precision not in VALID_PRECISIONS:
        raise ValueError(
            f"Unsupported precision {precision!r}; expected one of {VALID_PRECISIONS}."
        )
    if cpu_threads is not None and cpu_threads <= 0:
        raise ValueError(f"cpu_threads must be positive (got {cpu_threads}).")
    if inter_op_threads is not None and inter_op_threads <= 0:
        raise ValueError(f"inter_op_threads must be positive (got {inter_op_threads}).")
    keras, tf = _import_keras_and_tf()

    threading_mod = getattr(getattr(tf, "config", None), "threading", None)
    if threading_mod is not None:
        if cpu_threads is not None and hasattr(threading_mod, "set_intra_op_parallelism_threads"):
            try:
                threading_mod.set_intra_op_parallelism_threads(int(cpu_threads))
            except Exception:
                pass
        if inter_op_threads is not None and hasattr(threading_mod, "set_inter_op_parallelism_threads"):
            try:
                threading_mod.set_inter_op_parallelism_threads(int(inter_op_threads))
            except Exception:
                pass

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    if precision == "auto":
        policy_name = "float32"
        if gpus:
            policy_name = "mixed_float16"
            try:
                details = tf.config.experimental.get_device_details(gpus[0])
                cc = details.get("compute_capability", (0, 0))
                if isinstance(cc, (tuple, list)) and len(cc) >= 1 and int(cc[0]) >= 8:
                    policy_name = "mixed_bfloat16"
            except Exception:
                policy_name = "mixed_bfloat16"
    elif precision == "bf16":
        policy_name = "mixed_bfloat16"
    elif precision == "fp16":
        policy_name = "mixed_float16"
    else:
        policy_name = "float32"

    keras.mixed_precision.set_global_policy(policy_name)

    flash_enabled = False
    cfg_mod = getattr(keras, "config", None)
    if flash_attention and hasattr(cfg_mod, "enable_flash_attention"):
        try:
            cfg_mod.enable_flash_attention()
            flash_enabled = True
        except Exception:
            flash_enabled = False
    elif not flash_attention and hasattr(cfg_mod, "disable_flash_attention"):
        try:
            cfg_mod.disable_flash_attention()
        except Exception:
            pass

    if xla_jit:
        opt_mod = getattr(getattr(tf, "config", None), "optimizer", None)
        set_jit = getattr(opt_mod, "set_jit", None)
        if callable(set_jit):
            try:
                set_jit(True)
            except Exception:
                pass

    console.info(
        f"Keras/TF runtime configured: policy={policy_name} | gpus={len(gpus)} | "
        f"flash_attention={flash_enabled} | xla={xla_jit}",
        component="runtime",
    )
    return {
        "policy": policy_name,
        "num_gpus": len(gpus),
        "flash_attention": flash_enabled,
        "xla_jit": bool(xla_jit),
    }


def build_strategy(mode: str = "auto"):
    """Create the appropriate TensorFlow 2.x distribution strategy."""
    if mode not in VALID_STRATEGIES:
        raise ValueError(
            f"Unsupported strategy mode {mode!r}; expected one of {VALID_STRATEGIES}."
        )
    _keras, tf = _import_keras_and_tf()
    gpus = tf.config.list_physical_devices("GPU")

    if mode == "multi-worker":
        return tf.distribute.MultiWorkerMirroredStrategy()
    if mode == "mirrored":
        if not gpus:
            raise RuntimeError("Strategy 'mirrored' requested, but no GPUs were detected.")
        return tf.distribute.MirroredStrategy()
    if mode == "gpu":
        if not gpus:
            raise RuntimeError("Strategy 'gpu' requested, but no GPUs were detected.")
        return tf.distribute.OneDeviceStrategy(device="/GPU:0")
    if mode == "cpu":
        return tf.distribute.OneDeviceStrategy(device="/CPU:0")

    # auto: use MirroredStrategy (NCCL AllReduce) on multi-GPU, OneDeviceStrategy otherwise.
    if len(gpus) > 1:
        return tf.distribute.MirroredStrategy()
    if len(gpus) == 1:
        return tf.distribute.OneDeviceStrategy(device="/GPU:0")
    return tf.distribute.OneDeviceStrategy(device="/CPU:0")


def _build_serializable_classes():
    """Define registered Keras 3 layers/models lazily so imports work without TF/Keras."""
    keras, _tf = _import_keras_and_tf()
    ops = keras.ops
    register = keras.saving.register_keras_serializable

    @register(package="passgan")
    class LearnedPositionEmbedding(keras.layers.Layer):
        """Adds learned positional embeddings using pure Keras 3 ops."""

        def __init__(self, max_len: int, d_model: int, **kwargs: Any):
            super().__init__(**kwargs)
            self.max_len = int(max_len)
            self.d_model = int(d_model)
            self.pos_emb = keras.layers.Embedding(
                input_dim=self.max_len,
                output_dim=self.d_model,
                name="pos_embedding",
            )

        def call(self, inputs):
            seq_len = ops.shape(inputs)[1]
            positions = ops.arange(0, seq_len, dtype="int32")
            return inputs + self.pos_emb(positions)

        def get_config(self) -> Dict[str, Any]:
            cfg = super().get_config()
            cfg.update({"max_len": self.max_len, "d_model": self.d_model})
            return cfg

    @register(package="passgan")
    class DecoderBlock(keras.layers.Layer):
        """Pre-LN causal Transformer decoder block (MHA + FFN with residuals)."""

        def __init__(
            self,
            d_model: int,
            n_heads: int,
            ff_dim: int,
            dropout: float = 0.0,
            activation: str = "gelu",
            **kwargs: Any,
        ):
            super().__init__(**kwargs)
            self.d_model = int(d_model)
            self.n_heads = int(n_heads)
            self.ff_dim = int(ff_dim)
            self.dropout_rate = float(dropout)
            self.activation = str(activation)

            self.ln1 = keras.layers.LayerNormalization(epsilon=1e-5, name="ln1")
            # key_dim is per-head width so total Q/K/V width equals d_model.
            self.attn = keras.layers.MultiHeadAttention(
                num_heads=self.n_heads,
                key_dim=self.d_model // self.n_heads,
                dropout=self.dropout_rate,
                flash_attention=None,
                name="causal_mha",
            )
            self.attn_drop = keras.layers.Dropout(self.dropout_rate, name="attn_drop")
            self.ln2 = keras.layers.LayerNormalization(epsilon=1e-5, name="ln2")
            self.ffn_in = keras.layers.Dense(
                self.ff_dim, activation=self.activation, name="ffn_in"
            )
            self.ffn_out = keras.layers.Dense(self.d_model, name="ffn_out")
            self.ffn_drop = keras.layers.Dropout(self.dropout_rate, name="ffn_drop")

        def call(self, inputs, training: Optional[bool] = None):
            h = self.ln1(inputs)
            attn_out = self.attn(
                query=h,
                value=h,
                use_causal_mask=True,
                training=training,
            )
            attn_out = self.attn_drop(attn_out, training=training)
            x = inputs + attn_out

            h2 = self.ln2(x)
            ffn_out = self.ffn_out(self.ffn_in(h2))
            ffn_out = self.ffn_drop(ffn_out, training=training)
            return x + ffn_out

        def get_config(self) -> Dict[str, Any]:
            cfg = super().get_config()
            cfg.update(
                {
                    "d_model": self.d_model,
                    "n_heads": self.n_heads,
                    "ff_dim": self.ff_dim,
                    "dropout": self.dropout_rate,
                    "activation": self.activation,
                }
            )
            return cfg

    @register(package="passgan")
    class WarmupCosineSchedule(keras.optimizers.schedules.LearningRateSchedule):
        """Linear warmup followed by cosine decay using pure Keras 3 ops."""

        def __init__(
            self,
            peak_lr: float,
            warmup_steps: int,
            total_steps: int,
            min_lr_ratio: float = 0.1,
        ):
            super().__init__()
            self.peak_lr = float(peak_lr)
            self.warmup_steps = int(warmup_steps)
            self.total_steps = int(total_steps)
            self.min_lr_ratio = float(min_lr_ratio)

        def __call__(self, step):
            step_f = ops.cast(step, "float32")
            peak = ops.cast(self.peak_lr, "float32")
            min_lr = ops.cast(self.peak_lr * self.min_lr_ratio, "float32")
            warmup_f = ops.cast(max(1, self.warmup_steps), "float32")
            decay_steps = ops.cast(max(1, self.total_steps - self.warmup_steps), "float32")

            warmup_lr = peak * ((step_f + 1.0) / warmup_f)
            progress = ops.clip((step_f - ops.cast(self.warmup_steps, "float32")) / decay_steps, 0.0, 1.0)
            cosine = 0.5 * (1.0 + ops.cos(math.pi * progress))
            decay_lr = min_lr + (peak - min_lr) * cosine

            if self.warmup_steps <= 0:
                return decay_lr
            return ops.where(step_f < ops.cast(self.warmup_steps, "float32"), warmup_lr, decay_lr)

        def get_config(self) -> Dict[str, Any]:
            return {
                "peak_lr": self.peak_lr,
                "warmup_steps": self.warmup_steps,
                "total_steps": self.total_steps,
                "min_lr_ratio": self.min_lr_ratio,
            }

    return LearnedPositionEmbedding, DecoderBlock, WarmupCosineSchedule


def build_decoder_transformer(config: TransformerConfig):
    """Build a Keras 3 Functional byte-level decoder-only Transformer model."""
    validate_transformer_config(config)
    keras, _tf = _import_keras_and_tf()
    LearnedPositionEmbedding, DecoderBlock, _Schedule = _build_serializable_classes()

    inputs = keras.Input(shape=(config.block_size,), dtype="int32", name="tokens")
    x = keras.layers.Embedding(
        input_dim=config.vocab_size,
        output_dim=config.d_model,
        name="token_embedding",
    )(inputs)
    x = LearnedPositionEmbedding(
        max_len=config.block_size,
        d_model=config.d_model,
        name="position_embedding",
    )(x)
    if config.dropout > 0.0:
        x = keras.layers.Dropout(config.dropout, name="embed_drop")(x)

    for i in range(config.n_layers):
        x = DecoderBlock(
            d_model=config.d_model,
            n_heads=config.n_heads,
            ff_dim=config.ff_dim,
            dropout=config.dropout,
            activation=config.activation,
            name=f"block_{i}",
        )(x)

    x = keras.layers.LayerNormalization(epsilon=1e-5, name="ln_f")(x)
    # Keep final logits in float32 for stable softmax / cross-entropy under bf16/fp16.
    logits = keras.layers.Dense(
        config.vocab_size,
        use_bias=False,
        dtype="float32",
        name="lm_head",
    )(x)
    return keras.Model(inputs=inputs, outputs=logits, name="passgan_decoder_transformer")


def compile_transformer(
    model,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 500,
    total_steps: int = 50000,
    min_lr_ratio: float = 0.1,
    grad_accum_steps: int = 1,
    clipnorm: float = 1.0,
    jit_compile: bool = True,
):
    """Compile ``model`` with AdamW, warmup-cosine LR, causal CE loss, and optional XLA."""
    keras, _tf = _import_keras_and_tf()
    _Pos, _Blk, WarmupCosineSchedule = _build_serializable_classes()

    schedule = WarmupCosineSchedule(
        peak_lr=learning_rate,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=min_lr_ratio,
    )
    opt_kwargs: Dict[str, Any] = {
        "learning_rate": schedule,
        "weight_decay": weight_decay,
        "beta_1": 0.9,
        "beta_2": 0.95,
        "epsilon": 1e-8,
        "clipnorm": clipnorm,
    }
    if grad_accum_steps > 1:
        opt_kwargs["gradient_accumulation_steps"] = int(grad_accum_steps)
    optimizer = keras.optimizers.AdamW(**opt_kwargs)

    exclude_fn = getattr(optimizer, "exclude_from_weight_decay", None)
    if callable(exclude_fn):
        try:
            exclude_fn(var_names=["bias", "gamma", "beta", "embedding"])
        except Exception:
            pass

    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=optimizer, loss=loss, jit_compile=bool(jit_compile))
    return model


def load_transformer_model(model_path: str):
    """Load a saved ``.keras`` decoder-only Transformer checkpoint with custom objects."""
    keras, _tf = _import_keras_and_tf()
    LearnedPositionEmbedding, DecoderBlock, WarmupCosineSchedule = (
        _build_serializable_classes()
    )
    custom_objects = {
        "LearnedPositionEmbedding": LearnedPositionEmbedding,
        "DecoderBlock": DecoderBlock,
        "WarmupCosineSchedule": WarmupCosineSchedule,
        "passgan>LearnedPositionEmbedding": LearnedPositionEmbedding,
        "passgan>DecoderBlock": DecoderBlock,
        "passgan>WarmupCosineSchedule": WarmupCosineSchedule,
    }
    return keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)
