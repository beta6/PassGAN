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
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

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
VALID_BACKENDS = ("auto", "tensorflow", "jax")
VALID_VOCAB_ALIGNS = (1, 8, 16, 64)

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
    "micro": {  # ~3.3M params — fast training & sampling on 2-4 GB / older GPUs & CPU
        "n_layers": 4,
        "d_model": 256,
        "n_heads": 4,
        "ff_dim": 1024,
        "max_password_bytes": 16,
        "dropout": 0.0,
    },
    "mini": {  # ~10.9M params — quality/speed sweet spot for 4-6 GB / modest GPUs
        "n_layers": 6,
        "d_model": 384,
        "n_heads": 6,
        "ff_dim": 1536,
        "max_password_bytes": 16,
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


def align_vocab_size(min_vocab: int = DEFAULT_VOCAB_SIZE, multiple: int = 8) -> int:
    """Round ``min_vocab`` up to ``multiple`` for Tensor Core GEMM alignment (e.g., 259 -> 264)."""
    if min_vocab < 4:
        raise ValueError(f"min_vocab must be >= 4 (got {min_vocab}).")
    if multiple <= 0:
        raise ValueError(f"multiple must be positive (got {multiple}).")
    return ((min_vocab + multiple - 1) // multiple) * multiple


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
    def from_preset(
        cls, preset: str, vocab_align: int = 1, **overrides: Any
    ) -> "TransformerConfig":
        if preset not in MODEL_PRESETS:
            raise ValueError(
                f"Unknown preset {preset!r}; expected one of {tuple(MODEL_PRESETS)}."
            )
        merged = dict(MODEL_PRESETS[preset])
        merged.update({k: v for k, v in overrides.items() if v is not None})
        if "vocab_size" not in merged and vocab_align > 1:
            merged["vocab_size"] = align_vocab_size(DEFAULT_VOCAB_SIZE, multiple=vocab_align)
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


def _is_oom_error(exc: BaseException) -> bool:
    """Detect host RAM or accelerator OOM errors without importing TensorFlow."""
    if isinstance(exc, MemoryError):
        return True
    return any(cls.__name__ == "ResourceExhaustedError" for cls in type(exc).__mro__)


def _select_step_logits(
    next_logits_fn: Callable[[np.ndarray], np.ndarray],
    seqs: np.ndarray,
    pos_idx: int,
    step_logits_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
) -> np.ndarray:
    """Fetch only ``[B, vocab]`` logits at ``pos_idx`` and cast that slice to float64."""
    if step_logits_fn is not None:
        raw = np.asarray(step_logits_fn(seqs, pos_idx))
    else:
        raw = np.asarray(next_logits_fn(seqs))
    step = raw[:, pos_idx, :] if raw.ndim == 3 else raw
    return np.array(step, dtype=np.float64, copy=True)


def _sample_next_tokens_batch(
    step_logits: np.ndarray,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    rng: np.random.Generator,
    eos_id: int,
) -> np.ndarray:
    """Vectorized batch token sampling across all rows (no per-row Python loops)."""
    cur_bsz, vocab = step_logits.shape
    if temperature == 0.0:
        return np.argmax(step_logits, axis=1).astype(np.int32, copy=False)

    scaled = step_logits.astype(np.float32, copy=False) / np.float32(temperature)
    if top_k is not None and 0 < top_k < vocab:
        kth = np.partition(scaled, vocab - top_k, axis=1)[:, vocab - top_k : vocab - top_k + 1]
        scaled[scaled < kth] = -np.inf

    if top_p is not None and 0.0 < top_p < 1.0:
        order = np.argsort(scaled, axis=1)[:, ::-1]
        sorted_logits = np.take_along_axis(scaled, order, axis=1)
        row_max = np.max(sorted_logits, axis=1, keepdims=True)
        finite_row = np.isfinite(row_max[:, 0])
        safe_max = np.where(np.isfinite(row_max), row_max, np.float32(0.0))
        probs = np.exp(sorted_logits - safe_max)
        row_sums = probs.sum(axis=1, keepdims=True)
        safe_sums = np.where(row_sums > 0.0, row_sums, np.float32(1.0))
        probs /= safe_sums

        cum = np.cumsum(probs, axis=1)
        drop = cum > top_p
        drop[:, 1:] = drop[:, :-1]
        drop[:, 0] = False
        probs[drop] = 0.0

        kept_sums = probs.sum(axis=1, keepdims=True)
        valid_row = finite_row & np.isfinite(kept_sums[:, 0]) & (kept_sums[:, 0] > 0.0)
        safe_kept = np.where(kept_sums > 0.0, kept_sums, np.float32(1.0))
        cdf = np.cumsum(probs / safe_kept, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random((cur_bsz, 1), dtype=np.float32)
        picks = np.argmax(cdf >= u, axis=1)
        next_toks = order[np.arange(cur_bsz), picks].astype(np.int32, copy=False)
        if not bool(np.all(valid_row)):
            next_toks[~valid_row] = eos_id
        return next_toks

    row_max = np.max(scaled, axis=1, keepdims=True)
    finite_row = np.isfinite(row_max[:, 0])
    safe_max = np.where(np.isfinite(row_max), row_max, np.float32(0.0))
    probs = np.exp(scaled - safe_max)
    row_sums = probs.sum(axis=1, keepdims=True)
    valid_row = finite_row & np.isfinite(row_sums[:, 0]) & (row_sums[:, 0] > 0.0)
    safe_sums = np.where(row_sums > 0.0, row_sums, np.float32(1.0))
    cdf = np.cumsum(probs / safe_sums, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((cur_bsz, 1), dtype=np.float32)
    next_toks = np.argmax(cdf >= u, axis=1).astype(np.int32, copy=False)
    if not bool(np.all(valid_row)):
        next_toks[~valid_row] = eos_id
    return next_toks


def _encode_generated_batch_bytes(
    seqs: np.ndarray,
    generated_lens: np.ndarray,
    min_bytes: int,
    strict_utf8: bool,
    remaining: int,
) -> List[bytes]:
    """Encode generated ``[B, block_size]`` rows to UTF-8 ``bytes`` with an ASCII fast path.

    Rows containing only bytes ``< 128`` skip Python UTF-8 decode and re-encode completely,
    allowing callers to write raw bytes directly to binary streams or files.
    """
    if remaining <= 0 or seqs.shape[0] == 0:
        return []
    payload = seqs[:, 1:].astype(np.uint8, copy=False)
    payload_lens = np.maximum(0, generated_lens - 1)
    width = payload.shape[1]
    if width > 0:
        col = np.arange(width, dtype=np.int32)[None, :]
        non_ascii_row = np.any((payload >= 128) & (col < payload_lens[:, None]), axis=1)
    else:
        non_ascii_row = np.zeros(payload.shape[0], dtype=bool)
    all_ascii = not bool(np.any(non_ascii_row))

    batch_out: List[bytes] = []
    if all_ascii:
        for row in range(payload.shape[0]):
            n = int(payload_lens[row])
            if n == 0 and min_bytes > 0:
                continue
            batch_out.append(payload[row, :n].tobytes())
            if len(batch_out) >= remaining:
                break
        return batch_out

    for row in range(payload.shape[0]):
        n = int(payload_lens[row])
        if n == 0 and min_bytes > 0:
            continue
        raw = payload[row, :n].tobytes()
        if not non_ascii_row[row]:
            batch_out.append(raw)
        elif strict_utf8:
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            batch_out.append(raw)
        else:
            batch_out.append(raw.decode("utf-8", errors="replace").encode("utf-8"))
        if len(batch_out) >= remaining:
            break
    return batch_out


def _decode_generated_batch(
    seqs: np.ndarray,
    generated_lens: np.ndarray,
    min_bytes: int,
    strict_utf8: bool,
    remaining: int,
) -> List[str]:
    """Decode generated ``[B, block_size]`` rows directly from uint8 bytes (skips BOS at index 0)."""
    raw_rows = _encode_generated_batch_bytes(
        seqs, generated_lens, min_bytes=min_bytes, strict_utf8=strict_utf8, remaining=remaining
    )
    return [b.decode("utf-8") for b in raw_rows]


def iter_sampled_passwords(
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
    step_logits_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    sample_batch_fn: Optional[Callable[[int, Tuple[int, int]], Tuple[np.ndarray, np.ndarray]]] = None,
    adaptive_batch: bool = True,
) -> Iterator[List[str]]:
    """Stream generated passwords batch-by-batch using ``O(batch_size)`` RAM.

    ``next_logits_fn`` accepts padded ``int32`` tokens of shape ``[B, block_size]``
    and returns logits of shape ``[B, block_size, vocab_size]`` (or ``[B, vocab_size]``).
    When ``sample_batch_fn(cur_bsz, (seed0, seed1))`` is supplied, the full
    autoregressive decode loop executes inside the accelerator runtime and returns
    ``(seqs, generated_lens)`` once per batch. Otherwise, ``step_logits_fn(seqs, pos_idx)``
    or ``next_logits_fn(seqs)`` drives vectorized NumPy batch sampling. If
    ``adaptive_batch=True``, OOM errors automatically halve the batch size down to ``1``.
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
        return

    rng = np.random.default_rng(seed)
    prefix_tokens = tokenizer.encode_prefix(prefix)
    prefix_len = len(prefix_tokens)
    block_size = tokenizer.block_size
    emitted = 0
    active_batch_size = batch_size
    empty_batches = 0
    max_empty_batches = 16

    while emitted < num_samples:
        cur_bsz = min(active_batch_size, max(1, num_samples - emitted))
        oom_retry = False

        if sample_batch_fn is not None:
            seed_pair = (
                int(rng.integers(0, 2**31 - 1)),
                int(rng.integers(0, 2**31 - 1)),
            )
            try:
                seqs_raw, lens_raw = sample_batch_fn(cur_bsz, seed_pair)
                seqs = np.asarray(seqs_raw, dtype=np.int32)
                generated_lens = np.asarray(lens_raw, dtype=np.int32)
            except Exception as exc:
                if adaptive_batch and cur_bsz > 1 and _is_oom_error(exc):
                    new_bsz = max(1, cur_bsz // 2)
                    console.warn(
                        f"Out of memory at batch_size={cur_bsz}; retrying with batch_size={new_bsz}.",
                        component="sample",
                    )
                    active_batch_size = new_bsz
                    continue
                raise
        else:
            seqs = np.full((cur_bsz, block_size), tokenizer.pad_id, dtype=np.int32)
            seqs[:, :prefix_len] = prefix_tokens
            finished = np.zeros(cur_bsz, dtype=bool)
            generated_lens = np.full(cur_bsz, prefix_len, dtype=np.int32)

            for pos in range(prefix_len, block_size):
                # Query logits at token index (pos - 1) using a fixed block_size window.
                try:
                    if step_logits_fn is not None:
                        raw = np.asarray(step_logits_fn(seqs, pos - 1))
                    else:
                        raw = np.asarray(next_logits_fn(seqs))
                    step = raw[:, pos - 1, :] if raw.ndim == 3 else raw
                    step_logits = np.array(step, dtype=np.float32, copy=True)
                except Exception as exc:
                    if adaptive_batch and cur_bsz > 1 and _is_oom_error(exc):
                        new_bsz = max(1, cur_bsz // 2)
                        console.warn(
                            f"Out of memory at batch_size={cur_bsz}; retrying with batch_size={new_bsz}.",
                            component="sample",
                        )
                        active_batch_size = new_bsz
                        oom_retry = True
                        break
                    raise

                # Never emit PAD, BOS, or padded vocab rows >= tokenizer.vocab_size;
                # disallow EOS before min_bytes generated.
                if tokenizer.pad_id < step_logits.shape[1]:
                    step_logits[:, tokenizer.pad_id] = -np.inf
                if tokenizer.bos_id < step_logits.shape[1]:
                    step_logits[:, tokenizer.bos_id] = -np.inf
                if tokenizer.vocab_size < step_logits.shape[1]:
                    step_logits[:, tokenizer.vocab_size :] = -np.inf
                num_generated = pos - 1  # excludes BOS
                if num_generated < min_bytes and tokenizer.eos_id < step_logits.shape[1]:
                    step_logits[:, tokenizer.eos_id] = -np.inf

                next_toks = _sample_next_tokens_batch(
                    step_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    rng=rng,
                    eos_id=tokenizer.eos_id,
                )
                active = ~finished
                hit_eos = active & (next_toks == tokenizer.eos_id)
                write_mask = active & ~hit_eos
                if bool(np.any(write_mask)):
                    seqs[write_mask, pos] = next_toks[write_mask]
                    generated_lens[write_mask] = pos + 1
                finished |= hit_eos
                if bool(np.all(finished)):
                    break

            if oom_retry:
                continue

        batch_out = _decode_generated_batch(
            seqs,
            generated_lens,
            min_bytes=min_bytes,
            strict_utf8=strict_utf8,
            remaining=num_samples - emitted,
        )

        if not batch_out:
            empty_batches += 1
            if empty_batches >= max_empty_batches:
                raise RuntimeError(
                    "Sampling produced no valid UTF-8 candidates across "
                    f"{max_empty_batches} consecutive batches (pass --allow-invalid-utf8 "
                    "or check model training/temperature)."
                )
        else:
            empty_batches = 0
            emitted += len(batch_out)
            yield batch_out

        if progress_cb is not None:
            progress_cb(emitted, num_samples)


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
    step_logits_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    sample_batch_fn: Optional[Callable[[int, Tuple[int, int]], Tuple[np.ndarray, np.ndarray]]] = None,
    adaptive_batch: bool = True,
) -> List[str]:
    """Generate passwords autoregressively and return them as a list."""
    results: List[str] = []
    for batch in iter_sampled_passwords(
        next_logits_fn,
        tokenizer,
        num_samples=num_samples,
        batch_size=batch_size,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        prefix=prefix,
        min_bytes=min_bytes,
        strict_utf8=strict_utf8,
        seed=seed,
        progress_cb=progress_cb,
        step_logits_fn=step_logits_fn,
        sample_batch_fn=sample_batch_fn,
        adaptive_batch=adaptive_batch,
    ):
        results.extend(batch)
    return results


def iter_scored_passwords(
    next_logits_fn: Callable[[np.ndarray], np.ndarray],
    tokenizer: ByteTokenizer,
    passwords: Iterable[str],
    batch_size: int = 256,
    truncate: bool = False,
    adaptive_batch: bool = True,
    progress_cb: Optional[Callable[[int], None]] = None,
    score_batch_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
) -> Iterator[Tuple[str, float]]:
    """Stream exact natural-log probabilities ``log P(password)`` with bounded RAM.

    When ``score_batch_fn(x, y, weights)`` is supplied, exact sequence ``log P`` reduction
    runs on the accelerator and returns only ``[B]`` floats per batch instead of copying
    ``[B, block_size, vocab]`` back to CPU. Otherwise reads lazily in chunks, slices logits
    per row before casting to ``float64``, and halves batch size automatically on OOM.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive (got {batch_size}).")

    active_batch_size = batch_size
    scored_count = 0

    def _score_chunk(chunk: List[str]) -> Iterator[Tuple[str, float]]:
        nonlocal active_batch_size, scored_count
        pending: List[List[str]] = [chunk]
        while pending:
            cur = pending.pop(0)
            try:
                x, y, weights = tokenizer.encode_batch(cur, truncate=truncate)
                if score_batch_fn is not None:
                    batch_lps = np.asarray(score_batch_fn(x, y, weights), dtype=np.float64)
                    logits_raw = None
                else:
                    logits_raw = np.asarray(next_logits_fn(x))
                    batch_lps = None
            except Exception as exc:
                if adaptive_batch and len(cur) > 1 and _is_oom_error(exc):
                    mid = max(1, len(cur) // 2)
                    console.warn(
                        f"Out of memory while scoring batch_size={len(cur)}; retrying with batch_size={mid}.",
                        component="score",
                    )
                    active_batch_size = mid
                    pending.insert(0, cur[mid:])
                    pending.insert(0, cur[:mid])
                    continue
                raise

            if batch_lps is not None:
                for i, pw in enumerate(cur):
                    scored_count += 1
                    yield (pw, float(batch_lps[i]))
            else:
                assert logits_raw is not None
                for i, pw in enumerate(cur):
                    valid_len = int(np.sum(weights[i]))
                    row_logits = np.array(logits_raw[i, :valid_len, :], dtype=np.float64, copy=True)
                    if tokenizer.pad_id < row_logits.shape[1]:
                        row_logits[:, tokenizer.pad_id] = -np.inf
                    if tokenizer.bos_id < row_logits.shape[1]:
                        row_logits[:, tokenizer.bos_id] = -np.inf
                    if tokenizer.vocab_size < row_logits.shape[1]:
                        row_logits[:, tokenizer.vocab_size :] = -np.inf
                    row_log_probs = _log_softmax(row_logits)
                    row_lp = float(np.sum(row_log_probs[np.arange(valid_len), y[i, :valid_len]]))
                    scored_count += 1
                    yield (pw, row_lp)
            if progress_cb is not None:
                progress_cb(scored_count)

    chunk: List[str] = []
    for pw in passwords:
        if not truncate and len(pw.encode("utf-8")) > tokenizer.max_password_bytes:
            continue
        chunk.append(pw)
        if len(chunk) >= active_batch_size:
            yield from _score_chunk(chunk)
            chunk = []
    if chunk:
        yield from _score_chunk(chunk)


def score_passwords(
    next_logits_fn: Callable[[np.ndarray], np.ndarray],
    tokenizer: ByteTokenizer,
    passwords: Iterable[str],
    batch_size: int = 256,
    truncate: bool = False,
    adaptive_batch: bool = True,
    score_batch_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
) -> List[Tuple[str, float]]:
    """Compute exact natural-log probabilities ``log P(password)`` for every candidate."""
    return list(
        iter_scored_passwords(
            next_logits_fn,
            tokenizer,
            passwords,
            batch_size=batch_size,
            truncate=truncate,
            adaptive_batch=adaptive_batch,
            score_batch_fn=score_batch_fn,
        )
    )


def enumerate_top_k(
    next_logits_fn: Callable[[np.ndarray], np.ndarray],
    tokenizer: ByteTokenizer,
    max_candidates: int,
    beam_width: int = 256,
    prefix: str = "",
    min_bytes: int = 1,
    strict_utf8: bool = True,
    batch_size: Optional[int] = None,
    step_logits_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    adaptive_batch: bool = True,
) -> List[Tuple[str, float]]:
    """Beam-search ordered enumeration returning candidates sorted by descending ``log P``.

    When ``batch_size`` is set, active hypotheses are evaluated in chunks of at most
    ``batch_size`` so peak memory stays bounded even for large ``beam_width``.
    """
    if max_candidates <= 0:
        raise ValueError(f"max_candidates must be positive (got {max_candidates}).")
    if beam_width <= 0:
        raise ValueError(f"beam_width must be positive (got {beam_width}).")
    if min_bytes < 0:
        raise ValueError(f"min_bytes must be >= 0 (got {min_bytes}).")
    if batch_size is not None and batch_size <= 0:
        raise ValueError(f"batch_size must be positive or None (got {batch_size}).")

    prefix_tokens = tuple(tokenizer.encode_prefix(prefix))
    block_size = tokenizer.block_size
    active: List[Tuple[float, Tuple[int, ...]]] = [(0.0, prefix_tokens)]
    completed_heap: List[Tuple[float, str]] = []
    seen_completed: set[str] = set()
    active_batch_size = batch_size

    def _eval_chunk(
        chunk_items: List[Tuple[float, Tuple[int, ...]]], pos_idx: int
    ) -> np.ndarray:
        nonlocal active_batch_size
        n_items = len(chunk_items)
        batch = np.full((n_items, block_size), tokenizer.pad_id, dtype=np.int32)
        for i, (_lp, toks) in enumerate(chunk_items):
            batch[i, : len(toks)] = toks
        try:
            return _select_step_logits(
                next_logits_fn, batch, pos_idx, step_logits_fn=step_logits_fn
            )
        except Exception as exc:
            if adaptive_batch and n_items > 1 and _is_oom_error(exc):
                mid = max(1, n_items // 2)
                console.warn(
                    f"Out of memory during enumeration at batch_size={n_items}; retrying with batch_size={mid}.",
                    component="enum",
                )
                active_batch_size = mid
                left = _eval_chunk(chunk_items[:mid], pos_idx)
                right = _eval_chunk(chunk_items[mid:], pos_idx)
                return np.concatenate([left, right], axis=0)
            raise

    for pos in range(len(prefix_tokens), block_size + 1):
        if not active:
            break
        num_generated = pos - 1
        next_active: List[Tuple[float, Tuple[int, ...]]] = []

        start = 0
        while start < len(active):
            step_bsz = active_batch_size if active_batch_size is not None else len(active)
            chunk = active[start : start + step_bsz]
            start += len(chunk)

            step_logits = _eval_chunk(chunk, pos - 1)
            if tokenizer.pad_id < step_logits.shape[1]:
                step_logits[:, tokenizer.pad_id] = -np.inf
            if tokenizer.bos_id < step_logits.shape[1]:
                step_logits[:, tokenizer.bos_id] = -np.inf
            if tokenizer.vocab_size < step_logits.shape[1]:
                step_logits[:, tokenizer.vocab_size :] = -np.inf

            # Keep EOS mass in log_softmax so enumerated scores match exact score_passwords().
            log_probs = _log_softmax(step_logits)

            for i, (base_lp, toks) in enumerate(chunk):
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
                        if (
                            decoded is not None
                            and (decoded or min_bytes == 0)
                            and decoded not in seen_completed
                        ):
                            if len(completed_heap) < max_candidates:
                                heapq.heappush(completed_heap, (cand_lp, decoded))
                                seen_completed.add(decoded)
                            elif cand_lp > completed_heap[0][0]:
                                _evicted_lp, evicted_pw = heapq.heapreplace(
                                    completed_heap, (cand_lp, decoded)
                                )
                                seen_completed.discard(evicted_pw)
                                seen_completed.add(decoded)
                    elif pos < block_size:
                        next_active.append((cand_lp, (*toks, t_int)))

        next_active.sort(key=lambda item: item[0], reverse=True)
        active = next_active[:beam_width]

    return [(pw, lp) for lp, pw in sorted(completed_heap, key=lambda item: item[0], reverse=True)]


def configure_keras_backend(backend: str = "auto") -> str:
    """Select the Keras 3 backend (``tensorflow`` or ``jax``) before importing Keras."""
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}."
        )
    if backend == "auto":
        return os.environ.get("KERAS_BACKEND", "tensorflow").strip().lower() or "tensorflow"
    if backend == "jax":
        import importlib.util

        if importlib.util.find_spec("jax") is None:
            raise RuntimeError(
                "Keras backend 'jax' requested, but 'jax' is not installed. "
                "Install it with e.g. `pip install -U \"jax[cuda12]\"` (or `jax[cuda13]` / `jax`)."
            )
    os.environ["KERAS_BACKEND"] = backend
    return backend


def _active_keras_backend(keras_mod) -> str:
    backend_mod = getattr(keras_mod, "backend", None)
    fn = getattr(backend_mod, "backend", None)
    if callable(fn):
        try:
            return str(fn()).lower()
        except Exception:
            pass
    return os.environ.get("KERAS_BACKEND", "tensorflow").strip().lower() or "tensorflow"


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
    """Configure Keras 3 threading, mixed precision, Flash Attention, and XLA (TF or JAX)."""
    if precision not in VALID_PRECISIONS:
        raise ValueError(
            f"Unsupported precision {precision!r}; expected one of {VALID_PRECISIONS}."
        )
    if cpu_threads is not None and cpu_threads <= 0:
        raise ValueError(f"cpu_threads must be positive (got {cpu_threads}).")
    if inter_op_threads is not None and inter_op_threads <= 0:
        raise ValueError(f"inter_op_threads must be positive (got {inter_op_threads}).")

    import keras

    backend_name = _active_keras_backend(keras)
    num_gpus = 0
    policy_name = "float32"

    if backend_name == "jax":
        import jax  # type: ignore[import-untyped]

        gpu_devs = [d for d in jax.devices() if getattr(d, "platform", "") == "gpu"]
        num_gpus = len(gpu_devs)
        if precision == "auto":
            policy_name = "mixed_bfloat16" if num_gpus > 0 else "float32"
        elif precision == "bf16":
            policy_name = "mixed_bfloat16"
        elif precision == "fp16":
            policy_name = "mixed_float16"
        else:
            policy_name = "float32"
        keras.mixed_precision.set_global_policy(policy_name)
    else:
        _keras, tf = _import_keras_and_tf()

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
        num_gpus = len(gpus)
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass

        if precision == "auto":
            policy_name = "float32"
            if gpus:
                try:
                    details = tf.config.experimental.get_device_details(gpus[0])
                    cc = details.get("compute_capability", (0, 0))
                    if isinstance(cc, (tuple, list)) and len(cc) >= 1:
                        major = int(cc[0])
                        if major >= 8:
                            policy_name = "mixed_bfloat16"
                        elif major >= 7:
                            # Volta/Turing have FP16 Tensor Cores; older Pascal/Maxwell
                            # (SM 5.x/6.x) throttle FP16 heavily and should stay float32.
                            policy_name = "mixed_float16"
                        else:
                            policy_name = "float32"
                except Exception:
                    policy_name = "float32"
        elif precision == "bf16":
            policy_name = "mixed_bfloat16"
        elif precision == "fp16":
            policy_name = "mixed_float16"
        else:
            policy_name = "float32"

        keras.mixed_precision.set_global_policy(policy_name)

        if xla_jit:
            opt_mod = getattr(getattr(tf, "config", None), "optimizer", None)
            set_jit = getattr(opt_mod, "set_jit", None)
            if callable(set_jit):
                try:
                    set_jit(True)
                except Exception:
                    pass

    flash_enabled = False
    cfg_mod = getattr(keras, "config", None)
    if flash_attention and hasattr(cfg_mod, "enable_flash_attention"):
        try:
            cfg_mod.enable_flash_attention()
            is_flash_fn = getattr(cfg_mod, "is_flash_attention_enabled", None)
            if callable(is_flash_fn):
                flash_enabled = bool(is_flash_fn())
            else:
                flash_enabled = True
        except Exception:
            flash_enabled = False
        if not flash_enabled:
            console.info(
                f"Flash attention requested, but backend '{backend_name}' does not support it "
                "(using standard scaled dot-product attention).",
                component="runtime",
            )
    elif not flash_attention and hasattr(cfg_mod, "disable_flash_attention"):
        try:
            cfg_mod.disable_flash_attention()
        except Exception:
            pass

    console.info(
        f"Keras/TF runtime configured: backend={backend_name} | policy={policy_name} | "
        f"gpus={num_gpus} | flash_attention={flash_enabled} | xla={xla_jit}",
        component="runtime",
    )
    return {
        "backend": backend_name,
        "policy": policy_name,
        "num_gpus": num_gpus,
        "flash_attention": flash_enabled,
        "xla_jit": bool(xla_jit),
    }


def build_strategy(mode: str = "auto"):
    """Create the appropriate distribution strategy (TF ``tf.distribute`` or JAX ``DataParallel``)."""
    if mode not in VALID_STRATEGIES:
        raise ValueError(
            f"Unsupported strategy mode {mode!r}; expected one of {VALID_STRATEGIES}."
        )
    import keras

    backend_name = _active_keras_backend(keras)
    if backend_name == "jax":
        import jax  # type: ignore[import-untyped]

        gpu_devs = [d for d in jax.devices() if getattr(d, "platform", "") == "gpu"]
        if mode in ("mirrored", "gpu") and not gpu_devs:
            raise RuntimeError(f"Strategy {mode!r} requested, but no JAX GPUs were detected.")
        if mode in ("mirrored", "auto") and len(gpu_devs) > 1:
            dist_mod = getattr(keras, "distribution", None)
            if dist_mod is not None and hasattr(dist_mod, "DataParallel"):
                dp = dist_mod.DataParallel(devices=gpu_devs)
                dist_mod.set_distribution(dp)
                return dp
        return None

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
    import keras

    ops = keras.ops
    register = keras.saving.register_keras_serializable

    def _sublayer_dtype_kwargs(layer) -> Dict[str, Any]:
        # Propagate the parent layer's deserialized dtype_policy to child layers so
        # reloading a bf16/fp16 checkpoint under a different global policy matches.
        policy = getattr(layer, "dtype_policy", None)
        return {"dtype": policy} if policy is not None else {}

    def _match_dtype(tensor, ref):
        target = getattr(ref, "dtype", None)
        if target is not None and getattr(tensor, "dtype", None) != target:
            return ops.cast(tensor, target)
        return tensor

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
                **_sublayer_dtype_kwargs(self),
            )

        def call(self, inputs):
            seq_len = ops.shape(inputs)[1]
            positions = ops.arange(0, seq_len, dtype="int32")
            return inputs + _match_dtype(self.pos_emb(positions), inputs)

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
            dkw = _sublayer_dtype_kwargs(self)

            self.ln1 = keras.layers.LayerNormalization(epsilon=1e-5, name="ln1", **dkw)
            # key_dim is per-head width so total Q/K/V width equals d_model.
            self.attn = keras.layers.MultiHeadAttention(
                num_heads=self.n_heads,
                key_dim=self.d_model // self.n_heads,
                dropout=self.dropout_rate,
                flash_attention=None,
                name="causal_mha",
                **dkw,
            )
            self.attn_drop = keras.layers.Dropout(self.dropout_rate, name="attn_drop", **dkw)
            self.ln2 = keras.layers.LayerNormalization(epsilon=1e-5, name="ln2", **dkw)
            self.ffn_in = keras.layers.Dense(
                self.ff_dim, activation=self.activation, name="ffn_in", **dkw
            )
            self.ffn_out = keras.layers.Dense(self.d_model, name="ffn_out", **dkw)
            self.ffn_drop = keras.layers.Dropout(self.dropout_rate, name="ffn_drop", **dkw)

        def call(self, inputs, training: Optional[bool] = None):
            h = self.ln1(inputs)
            attn_out = self.attn(
                query=h,
                value=h,
                use_causal_mask=True,
                training=training,
            )
            attn_out = self.attn_drop(attn_out, training=training)
            x = inputs + _match_dtype(attn_out, inputs)

            h2 = self.ln2(x)
            ffn_out = self.ffn_out(self.ffn_in(h2))
            ffn_out = self.ffn_drop(ffn_out, training=training)
            return x + _match_dtype(ffn_out, x)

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
    import keras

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


def _build_distributed_adamw_class():
    """Build a registered AdamW subclass avoiding merge_call-inside-tf.cond under TF strategies.

    Keras 3.16's ``BaseOptimizer._backend_apply_gradients`` runs ``ops.cond`` in replica
    context whose branches invoke ``maybe_merge_call`` when ``gradient_accumulation_steps > 1``,
    which TensorFlow ``MirroredStrategy`` / ``MultiWorkerMirroredStrategy`` forbid. Running the
    branch in cross-replica context via ``merge_call`` fixes the crash and reduces accumulated
    gradients once per optimizer step instead of once per micro-batch.
    """
    keras, tf = _import_keras_and_tf()
    register = keras.saving.register_keras_serializable

    @register(package="passgan")
    class DistributedAdamW(keras.optimizers.AdamW):
        def _backend_apply_gradients(self, grads, trainable_variables):
            internal = getattr(getattr(tf, "__internal__", None), "distribute", None)
            supports_no_merge = getattr(internal, "strategy_supports_no_merge_call", None)
            in_cross = tf.distribute.in_cross_replica_context()
            if (
                not self.gradient_accumulation_steps
                or in_cross
                or (callable(supports_no_merge) and supports_no_merge())
            ):
                return super()._backend_apply_gradients(grads, trainable_variables)

            if self.global_clipnorm and self.global_clipnorm > 0:
                raise NotImplementedError(
                    "Distributed gradient accumulation does not support global_clipnorm; "
                    "use clipnorm instead."
                )

            def _unwrap(var):
                return var.value if isinstance(var, keras.Variable) else var

            raw_vars = [_unwrap(v) for v in trainable_variables]
            raw_accs = [
                _unwrap(self._accumulated_gradients[self._get_variable_index(v)])
                for v in trainable_variables
            ]
            grad_list = list(grads)

            def _accum_local(acc, grad):
                grad = tf.cast(grad, acc.dtype)
                if isinstance(grad, tf.IndexedSlices):
                    acc.scatter_add(grad)
                else:
                    acc.assign_add(grad)

            def _zero_local(acc):
                acc.assign(tf.zeros_like(acc))

            def _cross_replica(distribution, rep_grads, d_vars, d_accs):
                steps = int(self.gradient_accumulation_steps)
                is_update = tf.equal((self._iterations + 1) % steps, 0)

                def _do_accum():
                    for g, acc in zip(rep_grads, d_accs):
                        if g is not None:
                            distribution.extended.update(
                                acc, _accum_local, args=(g,), group=False
                            )

                def _do_update():
                    for g, acc in zip(rep_grads, d_accs):
                        if g is not None:
                            distribution.extended.update(
                                acc, _accum_local, args=(g,), group=False
                            )
                    # Reduce accumulated per-replica gradients once per optimizer step.
                    reduced = distribution.extended.batch_reduce_to(
                        tf.distribute.ReduceOp.SUM,
                        [(acc, v) for acc, v in zip(d_accs, d_vars)],
                    )
                    lr = self.learning_rate
                    inv_steps = 1.0 / float(steps)

                    def _apply_one(var, red_g, cur_lr):
                        g_avg = tf.cast(red_g, var.dtype) * tf.cast(inv_steps, var.dtype)
                        if self.clipnorm and self.clipnorm > 0:
                            g_avg = self._clip_by_norm(g_avg)
                        elif self.clipvalue and self.clipvalue > 0:
                            g_avg = tf.clip_by_value(g_avg, -self.clipvalue, self.clipvalue)
                        if self.weight_decay is not None and self._use_weight_decay(var):
                            var.assign_sub(
                                var
                                * tf.cast(self.weight_decay, var.dtype)
                                * tf.cast(cur_lr, var.dtype)
                            )
                        self.update_step(g_avg, var, cur_lr)

                    for red_g, v in zip(reduced, d_vars):
                        distribution.extended.update(
                            v, _apply_one, args=(red_g, lr), group=False
                        )

                    dep_tensors = []
                    for t in reduced:
                        vals = getattr(t, "values", None)
                        if vals is not None:
                            dep_tensors.extend(vals)
                        else:
                            dep_tensors.append(t)
                    with tf.control_dependencies(dep_tensors):
                        for a in self._accumulated_gradients:
                            if a is not None:
                                distribution.extended.update(
                                    _unwrap(a), _zero_local, group=False
                                )

                tf.cond(is_update, _do_update, _do_accum)
                if self.use_ema:
                    self._update_model_variables_moving_average(self._trainable_variables)
                    if self.ema_overwrite_frequency:
                        self._backend_maybe_overwrite_model_variables(
                            self._trainable_variables
                        )

            tf.distribute.get_replica_context().merge_call(
                _cross_replica, args=(grad_list, raw_vars, raw_accs)
            )

    return DistributedAdamW


def _needs_distributed_grad_accum(tf_mod) -> bool:
    dist_mod = getattr(tf_mod, "distribute", None)
    get_strat = getattr(dist_mod, "get_strategy", None)
    if not callable(get_strat):
        return False
    strat = get_strat()
    if int(getattr(strat, "num_replicas_in_sync", 1)) > 1:
        return True
    return "Mirrored" in type(strat).__name__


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
    steps_per_execution: int = 1,
):
    """Compile ``model`` with AdamW, warmup-cosine LR, causal CE loss, and optional XLA."""
    if steps_per_execution <= 0:
        raise ValueError(
            f"steps_per_execution must be positive (got {steps_per_execution})."
        )
    import keras

    backend_name = _active_keras_backend(keras)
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
    use_dist_adamw = False
    if backend_name == "tensorflow" and grad_accum_steps > 1:
        _k, tf = _import_keras_and_tf()
        use_dist_adamw = (
            hasattr(keras.optimizers.AdamW, "_backend_apply_gradients")
            and _needs_distributed_grad_accum(tf)
        )
    opt_cls = _build_distributed_adamw_class() if use_dist_adamw else keras.optimizers.AdamW
    optimizer = opt_cls(**opt_kwargs)

    exclude_fn = getattr(optimizer, "exclude_from_weight_decay", None)
    if callable(exclude_fn):
        try:
            exclude_fn(var_names=["bias", "gamma", "beta", "embedding"])
        except Exception:
            pass

    effective_spe = int(steps_per_execution)
    if backend_name == "tensorflow" and effective_spe > 1:
        _k, tf = _import_keras_and_tf()
        if _needs_distributed_grad_accum(tf):
            console.warn(
                f"Clamping steps_per_execution={effective_spe} to 1 under multi-replica "
                "TensorFlow strategy to avoid Keras 3.16/TF 2.22 multi_step_on_iterator crash.",
                component="compute",
            )
            effective_spe = 1

    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    compile_kwargs: Dict[str, Any] = {
        "optimizer": optimizer,
        "loss": loss,
        "jit_compile": bool(jit_compile),
    }
    if effective_spe > 1:
        compile_kwargs["steps_per_execution"] = effective_spe
    model.compile(**compile_kwargs)
    return model


def load_transformer_model(model_path: str):
    """Load a saved ``.keras`` decoder-only Transformer checkpoint with custom objects."""
    import keras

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
    if _active_keras_backend(keras) == "tensorflow" and hasattr(
        keras.optimizers.AdamW, "_backend_apply_gradients"
    ):
        DistributedAdamW = _build_distributed_adamw_class()
        custom_objects["DistributedAdamW"] = DistributedAdamW
        custom_objects["passgan>DistributedAdamW"] = DistributedAdamW
    return keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)
