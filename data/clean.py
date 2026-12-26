"""Filter password wordlists to printable ASCII lines within a maximum length."""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import console  # noqa: E402

_DISALLOWED_NO_SPACE = re.compile(
    r"[^a-zA-Z0-9!\"#$%&'()*+,\-./:;<=>?@[\]^_`{|}~]"
)
_DISALLOWED_ALLOW_SPACE = re.compile(
    r"[^a-zA-Z0-9 !\"#$%&'()*+,\-./:;<=>?@[\]^_`{|}~]"
)


def filter_ascii(binary_data: bytes) -> str:
    """Decode bytes as ASCII, silently dropping non-ASCII byte values."""
    if not isinstance(binary_data, (bytes, bytearray)):
        raise TypeError("binary_data must be bytes or bytearray.")
    return binary_data.decode("ascii", errors="ignore")


def clean_file(
    input_file: str,
    output_file: str,
    max_length: int = 10,
    allow_spaces: bool = False,
) -> Tuple[int, int]:
    """Filter ``input_file`` to clean ASCII lines of length ``1..max_length``.

    Returns:
        Tuple of ``(kept_count, skipped_count)``.
    """
    if not os.path.isfile(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")
    if not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"max_length must be a positive integer (got {max_length!r}).")

    input_real = os.path.realpath(input_file)
    output_real = os.path.realpath(output_file)
    if input_real == output_real:
        raise ValueError("input_file and output_file must not be the same file.")

    output_dir = os.path.dirname(os.path.abspath(output_file))
    os.makedirs(output_dir, exist_ok=True)

    pattern = _DISALLOWED_ALLOW_SPACE if allow_spaces else _DISALLOWED_NO_SPACE
    kept = 0
    skipped = 0
    # Report cleaning progress every second while streaming large wordlists.
    reporter = console.ProgressReporter(
        label="Cleaning", unit="lines", interval_seconds=1.0, component="clean"
    )
    console.task(
        f"Filtering {input_file} ({os.path.getsize(input_file) / (1024 * 1024):.1f} MiB) "
        f"-> {output_file} (max_length={max_length}, allow_spaces={allow_spaces})",
        component="clean",
    )

    with open(input_file, "rb") as in_file, open(
        output_file, "w", encoding="ascii"
    ) as out_file:
        for raw_line in in_file:
            line = filter_ascii(raw_line).rstrip("\r\n")
            if line and len(line) <= max_length and not pattern.search(line):
                out_file.write(line + "\n")
                kept += 1
            else:
                skipped += 1
            reporter.maybe_report(kept + skipped, extra=f"kept={kept:,} skipped={skipped:,}")

    console.ok(
        f"Finished cleaning: kept {kept:,}, skipped {skipped:,} -> {output_file}",
        component="clean",
    )
    return kept, skipped


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean a password wordlist to printable ASCII lines of bounded length."
    )
    parser.add_argument("input_file", help="Path to raw input wordlist.")
    parser.add_argument("output_file", help="Path to write cleaned wordlist.")
    parser.add_argument(
        "--max-length",
        "-l",
        type=int,
        default=10,
        help="Maximum password length to keep (default: 10).",
    )
    parser.add_argument(
        "--allow-spaces",
        action="store_true",
        help="Keep lines containing ASCII space characters.",
    )
    console.add_log_args(parser)
    args = parser.parse_args(argv)
    if args.max_length <= 0:
        parser.error("--max-length must be a positive integer.")
    if os.path.realpath(args.input_file) == os.path.realpath(args.output_file):
        parser.error("input_file and output_file must be different paths.")
    if not os.path.isfile(args.input_file):
        parser.error(f"Input file does not exist: {args.input_file}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    console.configure_from_args(args)
    console.info("Starting PassGAN wordlist cleaner...", component="clean")
    try:
        clean_file(
            args.input_file,
            args.output_file,
            max_length=args.max_length,
            allow_spaces=args.allow_spaces,
        )
    finally:
        console.close_logger()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
