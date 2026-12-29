"""Dataset loading, character map persistence, decoding, and n-gram evaluation utilities."""

from __future__ import annotations

import collections
import gc
import json
import os
import pickle
import queue
import random
import tempfile
import threading
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

import console

PAD_CHAR = "`"
UNK_TOKEN = "unk"


def tokenize_string(sample: str) -> Tuple[str, ...]:
    """Split a sample string into lowercase whitespace-separated tokens."""
    return tuple(sample.lower().split(" "))


class NgramLanguageModel:
    """Empirical n-gram language model for evaluating generated password samples."""

    def __init__(self, n: int, samples: Sequence[Sequence[str]], tokenize: bool = False):
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive integer (got {n!r}).")

        if tokenize:
            samples = [tokenize_string(str(sample)) for sample in samples]

        self._n = n
        # Store only aggregated n-gram counts (not raw sample tuples) to cut RAM usage sharply.
        self._ngram_counts: Dict[Tuple[str, ...], int] = collections.defaultdict(int)
        self._total_ngrams = 0

        for sample in samples:
            seq = tuple(sample)
            if len(seq) < n:
                continue
            for i in range(len(seq) - n + 1):
                self._ngram_counts[seq[i : i + n]] += 1
                self._total_ngrams += 1

    @property
    def total_ngrams(self) -> int:
        """Total number of n-gram occurrences counted."""
        return self._total_ngrams

    def ngrams(self) -> Iterator[Tuple[str, ...]]:
        """Yield all n-grams (with multiplicity) from the compact count table."""
        for ngram, count in self._ngram_counts.items():
            for _ in range(count):
                yield ngram

    def unique_ngrams(self) -> Set[Tuple[str, ...]]:
        """Return the set of distinct n-grams observed."""
        return set(self._ngram_counts.keys())

    def log_likelihood(self, ngram: Tuple[str, ...]) -> float:
        """Return natural log probability of ``ngram`` (``-inf`` if unseen)."""
        if self._total_ngrams == 0 or ngram not in self._ngram_counts:
            return -np.inf
        return float(np.log(self._ngram_counts[ngram]) - np.log(self._total_ngrams))

    def kl_to(self, p: "NgramLanguageModel") -> float:
        """Estimate KL divergence KL(p || self) over n-grams weighted by ``p`` counts."""
        if p._total_ngrams == 0:
            raise ValueError("Cannot compute KL divergence from an empty model.")
        total = 0.0
        for ng, count in p._ngram_counts.items():
            total += count * (p.log_likelihood(ng) - self.log_likelihood(ng))
        return float(total / p._total_ngrams)

    def cosine_sim_with(self, p: "NgramLanguageModel") -> float:
        """Compute cosine similarity between n-gram probability vectors."""
        p_ngrams = p.unique_ngrams()
        q_ngrams = self.unique_ngrams()
        if not p_ngrams or not q_ngrams:
            return 0.0

        p_dot_q = 0.0
        p_norm = 0.0
        q_norm = 0.0

        for ngram in p_ngrams:
            p_i = float(np.exp(p.log_likelihood(ngram)))
            q_i = float(np.exp(self.log_likelihood(ngram)))
            p_dot_q += p_i * q_i
            p_norm += p_i * p_i

        for ngram in q_ngrams:
            q_i = float(np.exp(self.log_likelihood(ngram)))
            q_norm += q_i * q_i

        denom = float(np.sqrt(p_norm) * np.sqrt(q_norm))
        if denom == 0.0:
            return 0.0
        return p_dot_q / denom

    def precision_wrt(self, p: "NgramLanguageModel") -> float:
        """Compute fraction of this model's n-gram occurrences present in ``p``."""
        if self._total_ngrams == 0:
            return 0.0
        num = 0
        denom = 0
        p_ngrams = p.unique_ngrams()
        for ngram, count in self._ngram_counts.items():
            if ngram in p_ngrams:
                num += count
            denom += count
        return float(num) / denom if denom > 0 else 0.0

    def recall_wrt(self, p: "NgramLanguageModel") -> float:
        """Compute recall of ``p``'s n-gram occurrences covered by this model."""
        return p.precision_wrt(self)

    def js_with(self, p: "NgramLanguageModel") -> float:
        """Compute Jensen-Shannon divergence (base 2, in [0, 1]) between models."""
        p_ngrams = p.unique_ngrams()
        q_ngrams = self.unique_ngrams()
        if not p_ngrams and not q_ngrams:
            return 0.0
        if not p_ngrams or not q_ngrams:
            return 1.0

        log_half = np.log(2.0)

        p_ngrams_list = list(p_ngrams)
        log_p = np.array([p.log_likelihood(ng) for ng in p_ngrams_list], dtype=np.float64)
        log_q = np.array([self.log_likelihood(ng) for ng in p_ngrams_list], dtype=np.float64)
        log_m = np.logaddexp(log_p - log_half, log_q - log_half)
        kl_p_m = np.sum(np.exp(log_p) * (log_p - log_m))

        q_ngrams_list = list(q_ngrams)
        log_p = np.array([p.log_likelihood(ng) for ng in q_ngrams_list], dtype=np.float64)
        log_q = np.array([self.log_likelihood(ng) for ng in q_ngrams_list], dtype=np.float64)
        log_m = np.logaddexp(log_p - log_half, log_q - log_half)
        kl_q_m = np.sum(np.exp(log_q) * (log_q - log_m))

        jsd = 0.5 * (kl_p_m + kl_q_m) / log_half
        return float(np.clip(jsd, 0.0, 1.0))


def _atomic_pickle_dump(data: object, target_path: str) -> None:
    """Write a pickle file atomically to prevent partial/corrupted files."""
    directory = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".charmap_", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(data, f, protocol=4)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _load_pickle_compat(path: str):
    """Load a pickle file, falling back to latin1 for legacy Python 2 pickles."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except UnicodeDecodeError:
        # Original RockYou pretrained charmaps were pickled with Python 2.
        console.warn(
            f"Legacy Python 2 pickle encoding detected in {path}; retrying with latin1.",
            component="utils",
        )
        with open(path, "rb") as f:
            return pickle.load(f, encoding="latin1")


def load_charmaps(input_dir: str) -> Tuple[Dict[str, int], List[str]]:
    """Load and validate ``charmap.pickle`` and ``inv_charmap.pickle``.

    Supports both Python 3 pickles and legacy Python 2 pickles (such as the
    original RockYou ``pretrained`` model). Only load pickle files from trusted
    sources.
    """
    charmap_path = os.path.join(input_dir, "charmap.pickle")
    inv_charmap_path = os.path.join(input_dir, "inv_charmap.pickle")

    if not os.path.isfile(charmap_path):
        raise FileNotFoundError(f"Missing charmap file: {charmap_path}")
    if not os.path.isfile(inv_charmap_path):
        raise FileNotFoundError(f"Missing inv_charmap file: {inv_charmap_path}")

    charmap = _load_pickle_compat(charmap_path)
    inv_charmap = _load_pickle_compat(inv_charmap_path)

    if not isinstance(charmap, dict) or not charmap:
        raise ValueError(f"Invalid charmap in {charmap_path}: expected non-empty dict.")
    if not isinstance(inv_charmap, list) or not inv_charmap:
        raise ValueError(
            f"Invalid inv_charmap in {inv_charmap_path}: expected non-empty list."
        )
    if len(charmap) != len(inv_charmap):
        raise ValueError(
            f"charmap length ({len(charmap)}) does not match inv_charmap length ({len(inv_charmap)})."
        )

    for char, idx in charmap.items():
        if not isinstance(idx, int) or not (0 <= idx < len(inv_charmap)):
            raise ValueError(f"Invalid index {idx!r} for character {char!r} in charmap.")
        if inv_charmap[idx] != char:
            raise ValueError(
                f"Inconsistent charmap/inv_charmap at index {idx}: "
                f"{char!r} != {inv_charmap[idx]!r}."
            )

    console.ok(
        f"Loaded character maps from {input_dir} (vocab={len(charmap)})",
        component="utils",
    )
    return charmap, inv_charmap


def save_charmaps(
    output_dir: str, charmap: Dict[str, int], inv_charmap: List[str]
) -> None:
    """Persist ``charmap.pickle`` and ``inv_charmap.pickle`` atomically."""
    os.makedirs(output_dir, exist_ok=True)
    _atomic_pickle_dump(charmap, os.path.join(output_dir, "charmap.pickle"))
    _atomic_pickle_dump(inv_charmap, os.path.join(output_dir, "inv_charmap.pickle"))
    console.ok(
        f"Saved character maps to {output_dir} (vocab={len(charmap)})",
        component="utils",
    )


def decode_samples(
    samples: Sequence[Sequence[int]],
    inv_charmap: Sequence[str],
    strip_padding: bool = False,
) -> List[Tuple[str, ...]] | List[str]:
    """Convert integer-encoded generator outputs into characters or strings."""
    if not inv_charmap:
        raise ValueError("inv_charmap must be non-empty.")

    vocab_size = len(inv_charmap)
    decoded_samples: List[Tuple[str, ...]] | List[str] = []

    for row in samples:
        chars = []
        for idx in row:
            int_idx = int(idx)
            if not (0 <= int_idx < vocab_size):
                raise ValueError(
                    f"Sample token index {int_idx} out of bounds for vocabulary size {vocab_size}."
                )
            chars.append(inv_charmap[int_idx])
        if strip_padding:
            # Strip trailing padding only so literal backticks inside passwords survive.
            decoded_samples.append("".join(chars).rstrip(PAD_CHAR))  # type: ignore[arg-type]
        else:
            decoded_samples.append(tuple(chars))  # type: ignore[arg-type]

    return decoded_samples


def load_dataset(
    path: str,
    max_length: int,
    tokenize: bool = False,
    max_vocab_size: int = 2048,
    encoding: str = "utf-8",
    errors: str = "replace",
    shuffle: bool = True,
    temp_output_path: Optional[str] = None,
    seed: Optional[int] = None,
) -> Tuple[List[str], Dict[str, int], List[str]]:
    """Stream, filter, pad, shuffle, and build character maps for a password file.

    Args:
        path: Path to input wordlist (one password per line).
        max_length: Maximum allowed password length; shorter lines are padded with ``PAD_CHAR``.
        tokenize: Retained for backwards compatibility (unused for password training).
        max_vocab_size: Maximum vocabulary size including ``'unk'``.
        encoding: Text encoding used when reading ``path``.
        errors: Error handling mode passed to ``open()``.
        shuffle: Whether to shuffle filtered lines in memory.
        temp_output_path: Optional path to write the formatted dataset to (disabled by default).
        seed: Optional random seed for deterministic shuffling.

    Returns:
        Tuple of ``(lines, charmap, inv_charmap)``.
    """
    del tokenize  # retained for backwards compatibility with original signature

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Training data file not found: {path}")
    if not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"max_length must be a positive integer (got {max_length!r}).")
    if not isinstance(max_vocab_size, int) or max_vocab_size < 2:
        raise ValueError(
            f"max_vocab_size must be at least 2 (got {max_vocab_size!r})."
        )

    lines: List[str] = []
    counts: collections.Counter[str] = collections.Counter()
    scanned = 0
    skipped = 0
    file_size_mb = os.path.getsize(path) / (1024 * 1024)
    # Report reading progress once per second so large wordlists never look frozen.
    reporter = console.ProgressReporter(
        label="Reading dataset", unit="lines", interval_seconds=1.0, component="data"
    )
    console.task(
        f"Streaming dataset from {path} ({file_size_mb:.1f} MiB, "
        f"max_length={max_length}, encoding={encoding})",
        component="data",
    )

    with open(path, "r", encoding=encoding, errors=errors) as f:
        for raw_line in f:
            scanned += 1
            line = raw_line.rstrip("\r\n")
            if not line or len(line) > max_length:
                skipped += 1
            else:
                # Pad shorter passwords with PAD_CHAR so every sample has fixed seq_length.
                padded = line + PAD_CHAR * (max_length - len(line))
                lines.append(padded)
                counts.update(padded)
            reporter.maybe_report(
                scanned, extra=f"kept={len(lines):,} skipped={skipped:,}"
            )

    # Always emit final read count before moving to shuffling/vocab building.
    reporter.maybe_report(
        scanned, extra=f"kept={len(lines):,} skipped={skipped:,}", force=True
    )

    if not lines:
        raise ValueError(
            f"No non-empty lines with length <= {max_length} found in {path!r}."
        )

    if shuffle:
        console.info(f"Shuffling {len(lines):,} password lines in memory...", component="data")
        random.Random(seed).shuffle(lines)
        console.ok(f"Shuffled {len(lines):,} lines.", component="data")

    if temp_output_path is not None:
        console.info(f"Writing formatted dataset copy to {temp_output_path}...", component="data")
        temp_dir = os.path.dirname(os.path.abspath(temp_output_path))
        os.makedirs(temp_dir, exist_ok=True)
        with open(temp_output_path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")
        console.ok(f"Saved formatted dataset copy to {temp_output_path}.", component="data")

    # Build character maps ordered by frequency, reserving index 0 for UNK_TOKEN.
    console.info(
        f"Building character vocabulary (observed={len(counts):,}, cap={max_vocab_size})...",
        component="data",
    )
    charmap: Dict[str, int] = {UNK_TOKEN: 0}
    inv_charmap: List[str] = [UNK_TOKEN]

    for char, _count in counts.most_common(max_vocab_size - 1):
        if char not in charmap:
            charmap[char] = len(inv_charmap)
            inv_charmap.append(char)

    console.ok(
        f"Loaded {len(lines):,} lines (skipped {skipped:,}, vocab size={len(charmap)})",
        component="data",
    )
    return lines, charmap, inv_charmap


def _choose_encoded_dtype(vocab_size: int) -> np.dtype:
    """Use 1 byte per char whenever vocab fits in uint8 (<= 256), else uint16."""
    if vocab_size <= 256:
        return np.dtype(np.uint8)
    if vocab_size <= 65536:
        return np.dtype(np.uint16)
    return np.dtype(np.int32)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.1f} KiB"
    if num_bytes < 1024 ** 3:
        return f"{num_bytes / (1024 ** 2):.1f} MiB"
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def _resolve_storage_mode(
    requested: str,
    estimated_array_bytes: int,
    max_dataset_ram_mb: Optional[float] = None,
    available_ram_bytes: Optional[int] = None,
) -> str:
    """Select 'memory' or 'disk' storage based on budget and available system RAM."""
    if requested in ("memory", "disk"):
        return requested
    if requested != "auto":
        raise ValueError(
            f"Unsupported storage mode {requested!r}; expected 'auto', 'memory', or 'disk'."
        )
    if max_dataset_ram_mb is not None:
        budget_bytes = int(max_dataset_ram_mb * 1024 * 1024)
    elif available_ram_bytes is not None:
        # Leave ample headroom for TensorFlow runtime, activations, and OS page cache.
        budget_bytes = max(64 * 1024 * 1024, int(available_ram_bytes * 0.25))
    else:
        budget_bytes = 512 * 1024 * 1024
    return "memory" if estimated_array_bytes <= budget_bytes else "disk"


class EncodedDataset:
    """Low-RAM encoded password dataset backed by a uint8/uint16 array or disk memmap.

    Avoids storing tens of millions of Python ``str`` objects in memory.
    In ``disk`` mode, batches are streamed in sequential chunks with shuffled
    chunk and intra-chunk order, keeping Python RAM bounded even for multi-GB dicts.
    """

    def __init__(
        self,
        data: np.ndarray,
        charmap: Dict[str, int],
        inv_charmap: List[str],
        sample_lines: List[str],
        storage: str,
        cache_path: Optional[str] = None,
        keep_cache: bool = True,
    ):
        self.data = data
        self.charmap = charmap
        self.inv_charmap = inv_charmap
        self.sample_lines = sample_lines
        self.storage = storage
        self.cache_path = cache_path
        self.keep_cache = keep_cache

    @property
    def num_lines(self) -> int:
        return int(self.data.shape[0])

    @property
    def seq_length(self) -> int:
        return int(self.data.shape[1])

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def estimated_ram_bytes(self) -> int:
        return int(self.data.nbytes) if self.storage == "memory" else 0

    def iter_batches(
        self,
        batch_size: int,
        rng: Optional[np.random.Generator] = None,
        chunk_size: int = 65536,
    ) -> Iterator[np.ndarray]:
        """Yield shuffled ``int32`` batches of shape ``(batch_size, seq_length)`` indefinitely."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive (got {batch_size}).")
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive (got {chunk_size}).")
        if self.num_lines < batch_size:
            raise ValueError(
                f"Dataset size ({self.num_lines}) is smaller than batch_size ({batch_size})."
            )

        generator = rng if rng is not None else np.random.default_rng()
        n = self.num_lines

        if self.storage == "memory":
            # Gather contiguous super-batches in int32 and slice sequentially to avoid
            # per-batch fancy indexing and dtype-cast overhead on every critic step.
            idx_dtype = np.int32 if n < (1 << 31) else np.int64
            super_batches = 256
            super_rows = max(batch_size, batch_size * super_batches)
            while True:
                indices = generator.permutation(n).astype(idx_dtype, copy=False)
                limit = (n // batch_size) * batch_size
                for block_start in range(0, limit, super_rows):
                    block_end = min(block_start + super_rows, limit)
                    block = self.data[indices[block_start:block_end]].astype(
                        np.int32, copy=False
                    )
                    for offset in range(0, len(block) - batch_size + 1, batch_size):
                        yield block[offset : offset + batch_size]
        else:
            # Disk mode: iterate shuffled chunks so I/O stays sequential and RAM stays O(chunk_size).
            effective_chunk = max(batch_size, int(chunk_size))
            ranges = [
                (start, min(start + effective_chunk, n))
                for start in range(0, n, effective_chunk)
            ]
            carry: Optional[np.ndarray] = None

            while True:
                chunk_order = generator.permutation(len(ranges))
                for chunk_id in chunk_order:
                    start, end = ranges[int(chunk_id)]
                    chunk = np.array(self.data[start:end], copy=True)
                    generator.shuffle(chunk)

                    if carry is not None and len(carry) > 0:
                        chunk = np.concatenate([carry, chunk], axis=0)
                        carry = None

                    usable = (len(chunk) // batch_size) * batch_size
                    for offset in range(0, usable, batch_size):
                        yield chunk[offset : offset + batch_size].astype(np.int32, copy=False)

                    if usable < len(chunk):
                        carry = chunk[usable:]

    def close(self) -> None:
        """Flush and release any underlying memmap handle (removing temp cache if requested)."""
        if isinstance(self.data, np.memmap):
            try:
                self.data.flush()
            except OSError:
                pass
            mmap_obj = getattr(self.data, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except OSError:
                    pass
        if not self.keep_cache and self.cache_path and os.path.isfile(self.cache_path):
            try:
                os.unlink(self.cache_path)
            except OSError:
                pass

    def __enter__(self) -> "EncodedDataset":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


_PREFETCH_END = object()


class PrefetchIterator:
    """Overlap CPU/disk batch preparation with GPU execution using a bounded queue."""

    def __init__(self, source: Iterator[np.ndarray], maxsize: int = 64):
        if maxsize <= 0:
            raise ValueError(f"maxsize must be positive (got {maxsize}).")
        self._source = source
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(
            target=self._produce, name="passgan-prefetch", daemon=True
        )
        self._thread.start()

    def _put(self, item: object) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _produce(self) -> None:
        try:
            for batch in self._source:
                if self._stop.is_set():
                    break
                if not self._put(batch):
                    break
        except BaseException as exc:  # pragma: no cover - verified via test
            self._error = exc
        finally:
            self._put(_PREFETCH_END)

    def __iter__(self) -> "PrefetchIterator":
        return self

    def __next__(self) -> np.ndarray:
        item = self._queue.get()
        if item is _PREFETCH_END:
            if self._error is not None:
                raise self._error
            raise StopIteration
        return item  # type: ignore[return-value]

    def close(self) -> None:
        """Stop the background producer thread cleanly."""
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=2.0)

    def __enter__(self) -> "PrefetchIterator":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _atomic_write_text(text: str, target_path: str) -> None:
    """Write UTF-8 text atomically so interrupted runs never leave truncated metadata."""
    directory = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".meta_", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


CACHE_MMAP_NAME = "dataset.mmap"
CACHE_META_NAME = "dataset_meta.json"
CACHE_SAMPLE_NAME = "sample_lines.txt"


def load_dataset_cache(
    cache_dir: str,
    charmap_dir: Optional[str] = None,
    max_length: Optional[int] = None,
    keep_cache: bool = True,
) -> EncodedDataset:
    """Reload a persisted disk-backed ``EncodedDataset`` cache for resuming training."""
    meta_path = os.path.join(cache_dir, CACHE_META_NAME)
    mmap_path = os.path.join(cache_dir, CACHE_MMAP_NAME)
    sample_path = os.path.join(cache_dir, CACHE_SAMPLE_NAME)
    maps_dir = charmap_dir if charmap_dir is not None else cache_dir

    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"Dataset cache metadata not found: {meta_path}")
    if not os.path.isfile(mmap_path):
        raise FileNotFoundError(f"Dataset cache mmap file not found: {mmap_path}")

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupted dataset cache metadata {meta_path}: {exc}") from exc

    try:
        num_lines = int(meta["num_lines"])
        seq_length = int(meta["seq_length"])
        dtype_name = str(meta["dtype"])
        dtype = np.dtype(dtype_name)
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid dataset cache metadata schema in {meta_path}: {exc}") from exc

    if num_lines <= 0 or seq_length <= 0:
        raise ValueError(
            f"Invalid cached shape ({num_lines}, {seq_length}) in {meta_path}."
        )
    if max_length is not None and seq_length != max_length:
        raise ValueError(
            f"Cached dataset seq_length ({seq_length}) does not match requested --seq-length ({max_length})."
        )

    expected_bytes = num_lines * seq_length * dtype.itemsize
    actual_bytes = os.path.getsize(mmap_path)
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Dataset cache {mmap_path} size mismatch: got {actual_bytes} bytes, expected {expected_bytes}."
        )

    charmap, inv_charmap = load_charmaps(maps_dir)
    if "vocab_size" in meta and int(meta["vocab_size"]) != len(inv_charmap):
        raise ValueError(
            f"Cached vocab_size ({meta['vocab_size']}) does not match charmap ({len(inv_charmap)})."
        )

    sample_lines: List[str] = []
    if os.path.isfile(sample_path):
        with open(sample_path, "r", encoding="utf-8", errors="replace") as f:
            sample_lines = [line.rstrip("\r\n") for line in f if line.rstrip("\r\n")]

    array = np.memmap(mmap_path, dtype=dtype, mode="r", shape=(num_lines, seq_length))
    console.ok(
        f"Reused cached dataset from {cache_dir} ({num_lines:,} rows, seq={seq_length}, "
        f"dtype={dtype.name}, JSD sample={len(sample_lines):,})",
        component="data",
    )
    return EncodedDataset(
        data=array,
        charmap=charmap,
        inv_charmap=inv_charmap,
        sample_lines=sample_lines,
        storage="disk",
        cache_path=mmap_path,
        keep_cache=keep_cache,
    )


def prepare_training_dataset(
    path: str,
    max_length: int,
    max_vocab_size: int = 2048,
    encoding: str = "utf-8",
    errors: str = "replace",
    storage: str = "auto",
    cache_dir: Optional[str] = None,
    max_dataset_ram_mb: Optional[float] = None,
    available_ram_bytes: Optional[int] = None,
    jsd_sample_size: int = 200000,
    write_chunk_rows: int = 65536,
    seed: Optional[int] = None,
    keep_cache: bool = False,
    persistent_cache: bool = False,
) -> EncodedDataset:
    """Build a memory-efficient ``EncodedDataset`` via two streaming passes over ``path``.

    Pass 1 counts valid lines, builds character frequencies, and captures a bounded
    reservoir sample for JSD evaluation. Pass 2 encodes padded lines directly into a
    compact ``uint8``/``uint16`` NumPy array (``memory``) or disk ``memmap`` (``disk``).
    When ``persistent_cache=True`` (used by ``train.py`` for resumable runs), metadata
    and ``sample_lines.txt`` are saved alongside ``dataset.mmap`` in ``cache_dir``.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Training data file not found: {path}")
    if not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"max_length must be a positive integer (got {max_length!r}).")
    if not isinstance(max_vocab_size, int) or max_vocab_size < 2:
        raise ValueError(f"max_vocab_size must be at least 2 (got {max_vocab_size!r}).")
    if jsd_sample_size < 0:
        raise ValueError(f"jsd_sample_size must be >= 0 (got {jsd_sample_size!r}).")
    if write_chunk_rows <= 0:
        raise ValueError(f"write_chunk_rows must be positive (got {write_chunk_rows!r}).")
    if storage not in ("auto", "memory", "disk"):
        raise ValueError(
            f"Unsupported storage mode {storage!r}; expected 'auto', 'memory', or 'disk'."
        )

    file_size = os.path.getsize(path)
    console.task(
        f"Pass 1/2: scanning {path} ({_format_bytes(file_size)}, "
        f"max_length={max_length}, jsd_sample={jsd_sample_size:,})",
        component="data",
    )

    counts: collections.Counter[str] = collections.Counter()
    reservoir: List[str] = []
    res_rng = random.Random(seed)
    scanned = 0
    valid = 0
    skipped = 0
    reporter1 = console.ProgressReporter(
        label="Pass 1/2 scanning", unit="lines", interval_seconds=1.0, component="data"
    )

    with open(path, "r", encoding=encoding, errors=errors) as f:
        for raw_line in f:
            scanned += 1
            line = raw_line.rstrip("\r\n")
            if not line or len(line) > max_length:
                skipped += 1
            else:
                padded = line + PAD_CHAR * (max_length - len(line))
                counts.update(padded)
                # Algorithm R reservoir sampling keeps JSD sample RAM strictly bounded.
                if jsd_sample_size > 0:
                    if valid < jsd_sample_size:
                        reservoir.append(padded)
                    else:
                        j = res_rng.randint(0, valid)
                        if j < jsd_sample_size:
                            reservoir[j] = padded
                valid += 1
            reporter1.maybe_report(scanned, extra=f"valid={valid:,} skipped={skipped:,}")

    reporter1.maybe_report(scanned, extra=f"valid={valid:,} skipped={skipped:,}", force=True)

    if valid == 0:
        raise ValueError(
            f"No non-empty lines with length <= {max_length} found in {path!r}."
        )

    charmap: Dict[str, int] = {UNK_TOKEN: 0}
    inv_charmap: List[str] = [UNK_TOKEN]
    for char, _cnt in counts.most_common(max_vocab_size - 1):
        if char not in charmap:
            charmap[char] = len(inv_charmap)
            inv_charmap.append(char)

    vocab_size = len(inv_charmap)
    dtype = _choose_encoded_dtype(vocab_size)
    est_bytes = valid * max_length * dtype.itemsize
    old_str_est = valid * max(64, max_length + 56)

    chosen_storage = _resolve_storage_mode(
        requested=storage,
        estimated_array_bytes=est_bytes,
        max_dataset_ram_mb=max_dataset_ram_mb,
        available_ram_bytes=available_ram_bytes,
    )
    console.info(
        f"Vocab={vocab_size} -> dtype={dtype.name} | compact size={_format_bytes(est_bytes)} "
        f"(vs ~{_format_bytes(old_str_est)} as Python strings) | storage={chosen_storage}",
        component="data",
    )

    # Pre-build ASCII lookup table for fast byte-table encoding on common ASCII datasets.
    ascii_lut = np.full(128, charmap[UNK_TOKEN], dtype=dtype)
    for ch, idx in charmap.items():
        if len(ch) == 1 and ord(ch) < 128:
            ascii_lut[ord(ch)] = idx
    unk_idx = charmap[UNK_TOKEN]
    pad_idx = charmap.get(PAD_CHAR, unk_idx)

    cache_path: Optional[str] = None
    if chosen_storage == "disk":
        target_dir = cache_dir if cache_dir is not None else tempfile.gettempdir()
        os.makedirs(target_dir, exist_ok=True)
        if persistent_cache:
            # Deterministic filename lets future --resume runs reuse the cache directly.
            cache_path = os.path.join(target_dir, CACHE_MMAP_NAME)
        else:
            fd, cache_path = tempfile.mkstemp(
                prefix="passgan_encoded_", suffix=".mmap", dir=target_dir
            )
            os.close(fd)
        console.info(f"Creating disk-backed memmap cache: {cache_path}", component="data")
        array: np.ndarray = np.memmap(
            cache_path, dtype=dtype, mode="w+", shape=(valid, max_length)
        )
    else:
        array = np.empty((valid, max_length), dtype=dtype)

    console.task(f"Pass 2/2: encoding {valid:,} passwords into {chosen_storage}...", component="data")
    buf_rows = min(write_chunk_rows, valid)
    write_buf = np.empty((buf_rows, max_length), dtype=dtype)
    buf_pos = 0
    written = 0
    reporter2 = console.ProgressReporter(
        label="Pass 2/2 encoding",
        total=valid,
        unit="lines",
        interval_seconds=1.0,
        component="data",
    )

    def _flush_buf() -> None:
        nonlocal buf_pos, written
        if buf_pos == 0:
            return
        array[written : written + buf_pos] = write_buf[:buf_pos]
        written += buf_pos
        buf_pos = 0

    with open(path, "r", encoding=encoding, errors=errors) as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line or len(line) > max_length:
                continue
            row = write_buf[buf_pos]
            line_len = len(line)
            if line.isascii():
                row[:line_len] = ascii_lut[np.frombuffer(line.encode("ascii"), dtype=np.uint8)]
            else:
                for col, ch in enumerate(line):
                    row[col] = charmap.get(ch, unk_idx)
            if line_len < max_length:
                row[line_len:] = pad_idx
            buf_pos += 1
            if buf_pos == buf_rows:
                _flush_buf()
                reporter2.maybe_report(written)

    _flush_buf()
    reporter2.maybe_report(written, force=True)

    if isinstance(array, np.memmap):
        array.flush()

    if persistent_cache and cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        if chosen_storage != "disk":
            cache_path = os.path.join(cache_dir, CACHE_MMAP_NAME)
            array.tofile(cache_path)
        meta = {
            "num_lines": int(written),
            "seq_length": int(max_length),
            "dtype": dtype.name,
            "vocab_size": int(vocab_size),
            "max_vocab_size": int(max_vocab_size),
            "encoding": encoding,
            "source_path": os.path.abspath(path),
            "source_size": int(file_size),
        }
        _atomic_write_text(
            json.dumps(meta, indent=2), os.path.join(cache_dir, CACHE_META_NAME)
        )
        if reservoir:
            _atomic_write_text(
                "\n".join(reservoir) + "\n",
                os.path.join(cache_dir, CACHE_SAMPLE_NAME),
            )
        console.info(f"Saved resumable dataset cache to {cache_dir}", component="data")

    del counts, write_buf
    gc.collect()

    console.ok(
        f"Prepared {written:,} encoded rows ({chosen_storage}, {dtype.name}, "
        f"JSD sample={len(reservoir):,})",
        component="data",
    )
    return EncodedDataset(
        data=array,
        charmap=charmap,
        inv_charmap=inv_charmap,
        sample_lines=reservoir,
        storage=chosen_storage,
        cache_path=cache_path,
        keep_cache=keep_cache,
    )
