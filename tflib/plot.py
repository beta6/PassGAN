"""Metric logging and optional plotting utilities for PassGAN training."""

from __future__ import annotations

import collections
import os
import pickle
import tempfile
import warnings
from typing import Dict

import numpy as np

import console

_since_beginning: Dict[str, Dict[int, float]] = collections.defaultdict(dict)
_since_last_flush: Dict[str, Dict[int, float]] = collections.defaultdict(dict)
_iter = [0]

output_dir = "."
_matplotlib_warned = False


def reset(new_output_dir: str = ".") -> None:
    """Reset logged metrics and iteration counter (useful for tests or new runs)."""
    global output_dir
    _since_beginning.clear()
    _since_last_flush.clear()
    _iter[0] = 0
    output_dir = new_output_dir


def load_state(new_output_dir: str, start_iter: int = 0) -> int:
    """Restore existing ``log.pkl`` metric history so resumed runs keep continuous plots."""
    reset(new_output_dir)
    _iter[0] = max(0, int(start_iter))
    log_path = os.path.join(new_output_dir, "log.pkl")
    if not os.path.isfile(log_path):
        return 0
    try:
        with open(log_path, "rb") as f:
            data = pickle.load(f)
    except Exception as exc:
        console.warn(f"Could not restore {log_path} ({exc}); starting fresh plot history.", component="plot")
        return 0
    if not isinstance(data, dict):
        return 0
    restored = 0
    for name, vals in data.items():
        if isinstance(vals, dict):
            _since_beginning[str(name)] = {int(k): float(v) for k, v in vals.items()}
            restored += len(vals)
    console.ok(
        f"Restored {len(_since_beginning)} metric series ({restored:,} points) from {log_path}",
        component="plot",
    )
    return restored


def tick() -> None:
    """Advance the global training iteration counter by one."""
    _iter[0] += 1


def plot(name: str, value: float) -> None:
    """Record a scalar metric value for the current iteration."""
    if not isinstance(name, str) or not name:
        raise ValueError("Metric name must be a non-empty string.")
    _since_last_flush[name][_iter[0]] = float(value)


def _get_pyplot():
    """Lazily import matplotlib pyplot with Agg backend, or return None if missing."""
    global _matplotlib_warned
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        if not _matplotlib_warned:
            msg = (
                "matplotlib is not installed; skipping plot image generation "
                "(metrics will still be printed and saved to log.pkl)."
            )
            console.warn(msg, component="plot")
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            _matplotlib_warned = True
        return None


def _atomic_pickle_dump(data: dict, target_path: str) -> None:
    """Write a pickle file atomically to avoid corruption on interruption."""
    directory = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".log_", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def flush(save_images: bool = True) -> None:
    """Print averaged metrics since the last flush, optionally save JPEGs, and persist log.pkl."""
    os.makedirs(output_dir, exist_ok=True)
    plt = _get_pyplot() if (save_images and _since_last_flush) else None
    prints = []
    fig = None
    ax = None

    try:
        for name, vals in _since_last_flush.items():
            if not vals:
                continue
            mean_val = float(np.mean(list(vals.values())))
            prints.append(f"{name}\t{mean_val}")
            _since_beginning[name].update(vals)

            if plt is not None:
                x_vals = np.sort(list(_since_beginning[name].keys()))
                y_vals = [_since_beginning[name][int(x)] for x in x_vals]
                # Reuse a single Figure across all metrics to avoid repeated allocation overhead.
                if fig is None or ax is None:
                    fig, ax = plt.subplots()
                else:
                    ax.clear()
                ax.plot(x_vals, y_vals)
                ax.set_xlabel("iteration")
                ax.set_ylabel(name)
                safe_name = name.replace(" ", "_").replace(os.sep, "_")
                fig.savefig(os.path.join(output_dir, f"{safe_name}.jpg"))
    finally:
        if plt is not None and fig is not None:
            plt.close(fig)

    console.prog(f"iter {_iter[0]} | " + " | ".join(prints), component="metrics")
    _since_last_flush.clear()

    serializable = {k: dict(v) for k, v in _since_beginning.items()}
    _atomic_pickle_dump(serializable, os.path.join(output_dir, "log.pkl"))
