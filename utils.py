"""Dataset loading, character map persistence, decoding, and n-gram evaluation utilities."""

from __future__ import annotations

import collections
import os
import pickle
import random
import tempfile
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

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
        self._samples: List[Tuple[str, ...]] = [tuple(ln) for ln in samples]
        self._ngram_counts: Dict[Tuple[str, ...], int] = collections.defaultdict(int)
        self._total_ngrams = 0

        for ngram in self.ngrams():
            self._ngram_counts[ngram] += 1
            self._total_ngrams += 1

    @property
    def total_ngrams(self) -> int:
        """Total number of n-gram occurrences counted."""
        return self._total_ngrams

    def ngrams(self) -> Iterator[Tuple[str, ...]]:
        """Yield all n-grams across all stored samples."""
        n = self._n
        for sample in self._samples:
            if len(sample) < n:
                continue
            for i in range(len(sample) - n + 1):
                yield sample[i : i + n]

    def unique_ngrams(self) -> Set[Tuple[str, ...]]:
        """Return the set of distinct n-grams observed."""
        return set(self._ngram_counts.keys())

    def log_likelihood(self, ngram: Tuple[str, ...]) -> float:
        """Return natural log probability of ``ngram`` (``-inf`` if unseen)."""
        if self._total_ngrams == 0 or ngram not in self._ngram_counts:
            return -np.inf
        return float(np.log(self._ngram_counts[ngram]) - np.log(self._total_ngrams))

    def kl_to(self, p: "NgramLanguageModel") -> float:
        """Estimate KL divergence KL(p || self) over n-grams sampled from ``p``."""
        if p._total_ngrams == 0:
            raise ValueError("Cannot compute KL divergence from an empty model.")
        ratios = [p.log_likelihood(ng) - self.log_likelihood(ng) for ng in p.ngrams()]
        return float(np.mean(ratios))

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

    return charmap, inv_charmap


def save_charmaps(
    output_dir: str, charmap: Dict[str, int], inv_charmap: List[str]
) -> None:
    """Persist ``charmap.pickle`` and ``inv_charmap.pickle`` atomically."""
    os.makedirs(output_dir, exist_ok=True)
    _atomic_pickle_dump(charmap, os.path.join(output_dir, "charmap.pickle"))
    _atomic_pickle_dump(inv_charmap, os.path.join(output_dir, "inv_charmap.pickle"))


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
            decoded_samples.append("".join(chars).replace(PAD_CHAR, ""))  # type: ignore[arg-type]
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

    with open(path, "r", encoding=encoding, errors=errors) as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line or len(line) > max_length:
                continue
            padded = line + PAD_CHAR * (max_length - len(line))
            lines.append(padded)
            counts.update(padded)

    if not lines:
        raise ValueError(
            f"No non-empty lines with length <= {max_length} found in {path!r}."
        )

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(lines)

    if temp_output_path is not None:
        temp_dir = os.path.dirname(os.path.abspath(temp_output_path))
        os.makedirs(temp_dir, exist_ok=True)
        with open(temp_output_path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")

    charmap: Dict[str, int] = {UNK_TOKEN: 0}
    inv_charmap: List[str] = [UNK_TOKEN]

    for char, _count in counts.most_common(max_vocab_size - 1):
        if char not in charmap:
            charmap[char] = len(inv_charmap)
            inv_charmap.append(char)

    print(f"loaded {len(lines)} lines in dataset (vocab size: {len(charmap)})")
    return lines, charmap, inv_charmap
