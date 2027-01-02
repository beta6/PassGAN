"""Colorful, thread-safe console status logging with optional plain-text logfile output.

Respects ``NO_COLOR``, non-TTY stdout detection, and ``--no-color``. All log files
are written as clean plain text with timestamps and flushed line-by-line so users
can monitor long-running jobs with ``tail -f``.
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import sys
import threading
import time
from typing import Optional, TextIO

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")

_COLORS = {
    "reset": "\x1b[0m",
    "dim": "\x1b[2m",
    "bold": "\x1b[1m",
    "cyan": "\x1b[36m",
    "green": "\x1b[32m",
    "yellow": "\x1b[33m",
    "red": "\x1b[31m",
    "blue": "\x1b[34m",
    "magenta": "\x1b[35m",
    "gray": "\x1b[90m",
}

_LEVEL_STYLES = {
    "TASK": ("bold", "magenta"),
    "INFO": ("cyan",),
    "OK": ("bold", "green"),
    "PROG": ("blue",),
    "WARN": ("bold", "yellow"),
    "ERROR": ("bold", "red"),
    "DEBUG": ("gray",),
}


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences so logfile entries stay plain and readable."""
    return _ANSI_ESCAPE_RE.sub("", text)


def format_duration(seconds: float) -> str:
    """Format elapsed or ETA seconds into a compact human-readable string."""
    secs = max(0, int(round(seconds)))
    hours, rem = divmod(secs, 3600)
    minutes, s = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {s:02d}s"
    if minutes > 0:
        return f"{minutes}m {s:02d}s"
    return f"{seconds:.1f}s" if seconds < 10 else f"{secs}s"


def _should_use_color(stream: TextIO, no_color: bool = False) -> bool:
    if no_color or os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("FORCE_COLOR") == "1":
        return True
    try:
        return bool(stream.isatty())
    except Exception:
        return False


class ConsoleLogger:
    """Thread-safe status logger writing colored lines to console and plain text to disk."""

    def __init__(
        self,
        log_file: Optional[str] = None,
        no_color: bool = False,
        verbose: bool = False,
        stream: Optional[TextIO] = None,
    ):
        self._lock = threading.Lock()
        # Keep explicit streams fixed; resolve sys.stdout dynamically so redirect_stdout works.
        self._explicit_stream: Optional[TextIO] = stream
        self._use_color = _should_use_color(
            stream if stream is not None else sys.stdout, no_color=no_color
        )
        self._verbose = bool(verbose)
        self._log_file_path: Optional[str] = log_file
        self._file_handle: Optional[TextIO] = None
        self._file_error_warned = False

        if log_file:
            self._open_log_file(log_file)

    @property
    def log_file_path(self) -> Optional[str]:
        return self._log_file_path

    @property
    def use_color(self) -> bool:
        return self._use_color

    def _open_log_file(self, path: str) -> None:
        if os.path.isdir(path):
            raise ValueError(f"Log path {path!r} is a directory, expected a file path.")
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        # Line-buffered UTF-8 append mode keeps history across restarts and works with tail -f.
        self._file_handle = open(path, "a", encoding="utf-8", buffering=1)

    def _style(self, text: str, *styles: str) -> str:
        if not self._use_color:
            return text
        prefix = "".join(_COLORS[s] for s in styles if s in _COLORS)
        return f"{prefix}{text}{_COLORS['reset']}" if prefix else text

    def _emit(self, level: str, message: str, component: Optional[str] = None) -> None:
        if level == "DEBUG" and not self._verbose:
            return

        now = datetime.datetime.now().strftime("%H:%M:%S")
        plain_tag = f"[{level:<5}]"
        comp_part = f"[{component}] " if component else ""
        plain_line = f"{now} {plain_tag} {comp_part}{strip_ansi(message)}"

        # Color timestamp, level tag, and component separately for quick visual scanning.
        ts_colored = self._style(now, "dim")
        tag_colored = self._style(plain_tag, *_LEVEL_STYLES.get(level, ("cyan",)))
        comp_colored = self._style(f"[{component}]", "bold") + " " if component else ""
        console_line = f"{ts_colored} {tag_colored} {comp_colored}{message}"

        with self._lock:
            if self._explicit_stream is not None:
                target = self._explicit_stream
            else:
                target = sys.stderr if level == "ERROR" else sys.stdout
            try:
                target.write(console_line + "\n")
                target.flush()
            except OSError:
                pass

            if self._file_handle is not None and not self._file_handle.closed:
                try:
                    self._file_handle.write(plain_line + "\n")
                    self._file_handle.flush()
                except OSError as exc:
                    if not self._file_error_warned:
                        self._file_error_warned = True
                        try:
                            sys.stderr.write(f"[WARN ] Failed writing log file: {exc}\n")
                        except OSError:
                            pass

    def task(self, message: str, component: Optional[str] = None) -> None:
        self._emit("TASK", message, component)

    def info(self, message: str, component: Optional[str] = None) -> None:
        self._emit("INFO", message, component)

    def ok(self, message: str, component: Optional[str] = None) -> None:
        self._emit("OK", message, component)

    def prog(self, message: str, component: Optional[str] = None) -> None:
        self._emit("PROG", message, component)

    def warn(self, message: str, component: Optional[str] = None) -> None:
        self._emit("WARN", message, component)

    def error(self, message: str, component: Optional[str] = None) -> None:
        self._emit("ERROR", message, component)

    def debug(self, message: str, component: Optional[str] = None) -> None:
        self._emit("DEBUG", message, component)

    def banner(self, title: str, subtitle: Optional[str] = None) -> None:
        line = "=" * max(40, min(72, len(title) + 8))
        self.task(self._style(line, "magenta"))
        self.task(self._style(title, "bold", "magenta"))
        if subtitle:
            self.info(subtitle)
        self.task(self._style(line, "magenta"))

    def close(self) -> None:
        with self._lock:
            if self._file_handle is not None and not self._file_handle.closed:
                try:
                    self._file_handle.flush()
                    self._file_handle.close()
                except OSError:
                    pass
                self._file_handle = None

    def __enter__(self) -> "ConsoleLogger":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class ProgressReporter:
    """Rate-limited progress reporter computing completion %, throughput, and ETA."""

    def __init__(
        self,
        label: str,
        total: Optional[int] = None,
        unit: str = "items",
        interval_seconds: float = 2.0,
        component: Optional[str] = None,
        logger: Optional[ConsoleLogger] = None,
    ):
        self.label = label
        self.total = total
        self.unit = unit
        self.interval_seconds = max(0.0, float(interval_seconds))
        self.component = component
        self._logger = logger
        self.start_time = time.monotonic()
        self._last_report = 0.0

    def maybe_report(
        self, current: int, extra: Optional[str] = None, force: bool = False
    ) -> bool:
        """Emit a progress message if ``interval_seconds`` elapsed or ``force`` is True."""
        now = time.monotonic()
        if not force and self._last_report > 0 and (now - self._last_report) < self.interval_seconds:
            return False

        self._last_report = now
        elapsed = max(1e-6, now - self.start_time)
        rate = current / elapsed
        parts = [f"{self.label}: {current:,}"]
        if self.total and self.total > 0:
            pct = min(100.0, (current / self.total) * 100.0)
            parts[0] = f"{self.label}: {current:,}/{self.total:,} ({pct:.1f}%)"
            remaining = max(0, self.total - current)
            if rate > 0 and remaining > 0:
                parts.append(f"ETA {format_duration(remaining / rate)}")
        parts.append(f"{rate:,.1f} {self.unit}/s")
        parts.append(f"elapsed {format_duration(elapsed)}")
        if extra:
            parts.append(extra)

        log = self._logger if self._logger is not None else get_logger()
        log.prog(" | ".join(parts), component=self.component)
        return True


_global_lock = threading.Lock()
_global_logger: Optional[ConsoleLogger] = None


def get_logger() -> ConsoleLogger:
    """Return the active process-wide logger, creating a default one lazily."""
    global _global_logger
    with _global_lock:
        if _global_logger is None:
            _global_logger = ConsoleLogger()
        return _global_logger


def configure(
    log_file: Optional[str] = None,
    no_color: bool = False,
    verbose: bool = False,
    stream: Optional[TextIO] = None,
) -> ConsoleLogger:
    """Replace and return the global logger (closes any previously opened logfile)."""
    global _global_logger
    with _global_lock:
        old = _global_logger
        new_logger = ConsoleLogger(
            log_file=log_file, no_color=no_color, verbose=verbose, stream=stream
        )
        _global_logger = new_logger
    if old is not None:
        old.close()
    if log_file:
        new_logger.info(f"Saving plain-text session log to: {log_file}", component="log")
    return new_logger


def close_logger() -> None:
    """Close the active global logger's logfile handle if open."""
    global _global_logger
    with _global_lock:
        old = _global_logger
        _global_logger = None
    if old is not None:
        old.close()


def add_log_args(parser: argparse.ArgumentParser) -> None:
    """Register shared console output and logfile flags on ``parser``."""
    group = parser.add_argument_group("logging & console output")
    group.add_argument(
        "--log-file",
        default=None,
        dest="log_file",
        help="Append plain-text timestamped logs to this file (flushed live).",
    )
    group.add_argument(
        "--no-color",
        action="store_true",
        dest="no_color",
        help="Disable ANSI colors in console output.",
    )
    group.add_argument(
        "--verbose",
        action="store_true",
        help="Print additional debug/detail messages.",
    )


def configure_from_args(
    args: argparse.Namespace,
    stream: Optional[TextIO] = None,
) -> ConsoleLogger:
    """Configure the global logger using flags registered by ``add_log_args``."""
    return configure(
        log_file=getattr(args, "log_file", None),
        no_color=getattr(args, "no_color", False),
        verbose=getattr(args, "verbose", False),
        stream=stream,
    )


def task(message: str, component: Optional[str] = None) -> None:
    get_logger().task(message, component)


def info(message: str, component: Optional[str] = None) -> None:
    get_logger().info(message, component)


def ok(message: str, component: Optional[str] = None) -> None:
    get_logger().ok(message, component)


def prog(message: str, component: Optional[str] = None) -> None:
    get_logger().prog(message, component)


def warn(message: str, component: Optional[str] = None) -> None:
    get_logger().warn(message, component)


def error(message: str, component: Optional[str] = None) -> None:
    get_logger().error(message, component)


def debug(message: str, component: Optional[str] = None) -> None:
    get_logger().debug(message, component)
