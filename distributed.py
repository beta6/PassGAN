"""Multi-computer LAN coordination for PassGAN sampling and training.

Uses only the Python standard library and NumPy (no ``pickle`` over the network).
Supports heterogeneous CPU/GPU workers, optional Bearer token authentication,
bounded memory streaming, lease-based shard recovery, and exact weighted
synchronous gradient aggregation.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hmac
import http.server
import json
import math
import os
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import console

DEFAULT_LAN_HOST = "127.0.0.1"
DEFAULT_LAN_PORT = 8765
DEFAULT_SHARD_SIZE = 65536
DEFAULT_LEASE_SECONDS = 300.0
DEFAULT_MAX_CONTROL_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_TENSOR_BYTES = 256 * 1024 * 1024
ENV_LAN_TOKEN = "PASSGAN_LAN_TOKEN"

_ALLOWED_DTYPES = {
    "float32": np.dtype("<f4"),
    "float64": np.dtype("<f8"),
    "int32": np.dtype("<i4"),
    "int64": np.dtype("<i8"),
}
_HEADER_LEN_STRUCT = struct.Struct(">I")


# ---------------------------------------------------------------------------
# Safe binary tensor serialization (no pickle)
# ---------------------------------------------------------------------------


def pack_arrays(
    arrays: Sequence[Tuple[str, np.ndarray]],
    compress: bool = False,
    require_finite: bool = False,
    max_payload_bytes: int = DEFAULT_MAX_TENSOR_BYTES,
) -> bytes:
    """Serialize named NumPy arrays into a safe, length-prefixed binary frame."""
    meta: List[Dict[str, Any]] = []
    chunks: List[bytes] = []
    total_raw_bytes = 0

    for name, arr in arrays:
        if not isinstance(name, str) or not name:
            raise ValueError("Array name must be a non-empty string.")
        np_arr = np.asarray(arr)
        dtype_name = np_arr.dtype.name
        if dtype_name not in _ALLOWED_DTYPES:
            raise ValueError(
                f"Unsupported dtype {dtype_name!r} for array {name!r}; "
                f"allowed: {sorted(_ALLOWED_DTYPES)}."
            )
        target_dtype = _ALLOWED_DTYPES[dtype_name]
        contig = np.asarray(np_arr, dtype=target_dtype, order="C")
        if require_finite and np.issubdtype(contig.dtype, np.floating):
            if not np.all(np.isfinite(contig)):
                raise ValueError(f"Non-finite values detected in array {name!r}.")
        raw = contig.tobytes()
        total_raw_bytes += len(raw)
        if total_raw_bytes > max_payload_bytes:
            raise ValueError(
                f"Packed payload exceeds max_payload_bytes ({max_payload_bytes})."
            )
        meta.append(
            {
                "name": name,
                "shape": list(contig.shape),
                "dtype": dtype_name,
                "nbytes": len(raw),
            }
        )
        chunks.append(raw)

    body = b"".join(chunks)
    if compress and body:
        body = zlib.compress(body, level=1)

    header = json.dumps({"compressed": bool(compress), "arrays": meta}).encode("utf-8")
    frame = _HEADER_LEN_STRUCT.pack(len(header)) + header + body
    if len(frame) > max_payload_bytes:
        raise ValueError(
            f"Serialized frame exceeds max_payload_bytes ({max_payload_bytes})."
        )
    return frame


def unpack_arrays(
    frame: bytes,
    require_finite: bool = False,
    max_payload_bytes: int = DEFAULT_MAX_TENSOR_BYTES,
) -> List[Tuple[str, np.ndarray]]:
    """Deserialize a frame produced by ``pack_arrays`` with strict validation."""
    if len(frame) > max_payload_bytes:
        raise ValueError(
            f"Frame size {len(frame)} exceeds max_payload_bytes ({max_payload_bytes})."
        )
    if len(frame) < _HEADER_LEN_STRUCT.size:
        raise ValueError("Truncated frame: missing header length.")

    (header_len,) = _HEADER_LEN_STRUCT.unpack_from(frame, 0)
    header_end = _HEADER_LEN_STRUCT.size + header_len
    if header_len <= 0 or header_end > len(frame):
        raise ValueError("Malformed frame: invalid header length.")

    try:
        header = json.loads(frame[_HEADER_LEN_STRUCT.size : header_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed frame header JSON: {exc}") from exc

    if not isinstance(header, dict) or not isinstance(header.get("arrays"), list):
        raise ValueError("Malformed frame header schema.")

    compressed = bool(header.get("compressed", False))
    array_specs = header["arrays"]

    expected_total = 0
    for spec in array_specs:
        if not isinstance(spec, dict):
            raise ValueError("Invalid array metadata entry.")
        dtype_name = spec.get("dtype")
        shape = spec.get("shape")
        nbytes = spec.get("nbytes")
        name = spec.get("name")
        if (
            not isinstance(name, str)
            or not name
            or dtype_name not in _ALLOWED_DTYPES
            or not isinstance(shape, list)
            or not all(isinstance(d, int) and d >= 0 for d in shape)
            or not isinstance(nbytes, int)
            or nbytes < 0
        ):
            raise ValueError(f"Invalid array metadata entry: {spec!r}")
        dtype = _ALLOWED_DTYPES[dtype_name]
        elem_count = math.prod(shape) if shape else 1
        if elem_count * dtype.itemsize != nbytes:
            raise ValueError(f"Byte-length mismatch for array {name!r}.")
        expected_total += nbytes
        if expected_total > max_payload_bytes:
            raise ValueError("Declared uncompressed payload exceeds max_payload_bytes.")

    raw_body = frame[header_end:]
    if compressed:
        decomp = zlib.decompressobj()
        try:
            body = decomp.decompress(raw_body, max_length=expected_total + 1)
            body += decomp.flush()
        except zlib.error as exc:
            raise ValueError(f"Corrupt compressed payload: {exc}") from exc
        if not decomp.eof or len(body) != expected_total:
            raise ValueError("Compressed payload length mismatch.")
    else:
        body = raw_body
        if len(body) != expected_total:
            raise ValueError(
                f"Payload length mismatch: got {len(body)}, expected {expected_total}."
            )

    result: List[Tuple[str, np.ndarray]] = []
    offset = 0
    for spec in array_specs:
        dtype = _ALLOWED_DTYPES[spec["dtype"]]
        shape = tuple(spec["shape"])
        nbytes = spec["nbytes"]
        arr = np.frombuffer(body, dtype=dtype, count=math.prod(shape) if shape else 1, offset=offset)
        arr = arr.reshape(shape).copy()
        if require_finite and np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values detected in array {spec['name']!r}.")
        result.append((spec["name"], arr))
        offset += nbytes
    return result


# ---------------------------------------------------------------------------
# Auth & HTTP client helpers
# ---------------------------------------------------------------------------


def _normalize_token(token: Optional[str]) -> Optional[str]:
    if token is None:
        return None
    stripped = token.strip()
    return stripped or None


def _check_auth(headers, expected_token: Optional[str]) -> bool:
    if expected_token is None:
        return True
    auth = headers.get("Authorization", "")
    prefix = "Bearer "
    if not auth.startswith(prefix):
        return False
    supplied = auth[len(prefix) :]
    return hmac.compare_digest(supplied, expected_token)


def _auth_headers(token: Optional[str], content_type: Optional[str] = None) -> Dict[str, str]:
    hdrs: Dict[str, str] = {}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    if content_type:
        hdrs["Content-Type"] = content_type
    return hdrs


def _http_request(
    base_url: str,
    method: str,
    path: str,
    body: Optional[bytes] = None,
    content_type: Optional[str] = None,
    token: Optional[str] = None,
    timeout: float = 60.0,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    url = base_url.rstrip("/") + path
    hdrs = _auth_headers(token, content_type)
    if extra_headers:
        hdrs.update(extra_headers)
    req = urllib.request.Request(
        url,
        data=body,
        headers=hdrs,
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


class _BaseJSONHandler(http.server.BaseHTTPRequestHandler):
    """Minimal authenticated HTTP handler with bounded request body reads."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress noisy per-request access logs during high-throughput LAN runs.
        return

    def _send_bytes(
        self, status: int, content_type: str, payload: bytes, extra_headers: Optional[Dict[str, str]] = None
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if payload:
            self.wfile.write(payload)

    def _send_json(
        self, status: int, obj: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None
    ) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self._send_bytes(status, "application/json", payload, extra_headers)

    def _read_body(self, max_bytes: int) -> Optional[bytes]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(411, {"error": "Missing Content-Length header."})
            return None
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return None
        if length < 0 or length > max_bytes:
            self._send_json(413, {"error": f"Payload exceeds limit of {max_bytes} bytes."})
            return None
        if length == 0:
            return b""
        data = self.rfile.read(length)
        if len(data) != length:
            self._send_json(400, {"error": "Truncated request body."})
            return None
        return data

    def _authorize(self) -> bool:
        token = getattr(self.server, "auth_token", None)
        if not _check_auth(self.headers, token):
            self._send_json(401, {"error": "Unauthorized."})
            return False
        return True


class _QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


# ---------------------------------------------------------------------------
# Distributed Sampling (fault-tolerant pull-based shard queue)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Shard:
    shard_id: int
    num_samples: int
    seed: Optional[int]
    assigned_to: Optional[str] = None
    lease_expires_at: float = 0.0
    completed: bool = False


class ShardQueue:
    """Thread-safe shard scheduler with lease expiry and idempotent completion."""

    def __init__(
        self,
        total_samples: int,
        shard_size: int = DEFAULT_SHARD_SIZE,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        base_seed: Optional[int] = None,
        clock: Callable[[], float] = time.monotonic,
        adaptive: bool = False,
    ):
        if total_samples <= 0:
            raise ValueError(f"total_samples must be positive (got {total_samples}).")
        if shard_size <= 0:
            raise ValueError(f"shard_size must be positive (got {shard_size}).")
        if lease_seconds <= 0:
            raise ValueError(f"lease_seconds must be positive (got {lease_seconds}).")

        self._lock = threading.Lock()
        self._total_samples = total_samples
        self._shard_size = shard_size
        self._lease_seconds = lease_seconds
        self._base_seed = base_seed
        self._clock = clock
        self._adaptive = bool(adaptive)
        self._completed_samples = 0
        self._completed_count = 0
        self._next_shard_id = 0
        self._remaining_unassigned = total_samples if self._adaptive else 0

        self._shards: Dict[int, _Shard] = {}
        self._pending: collections.deque[int] = collections.deque()

        if not self._adaptive:
            remaining = total_samples
            shard_id = 0
            while remaining > 0:
                count = min(shard_size, remaining)
                seed = (base_seed + shard_id) if base_seed is not None else None
                self._shards[shard_id] = _Shard(shard_id=shard_id, num_samples=count, seed=seed)
                self._pending.append(shard_id)
                remaining -= count
                shard_id += 1
            self._next_shard_id = shard_id

    def _reclaim_expired_locked(self, now: float) -> None:
        for shard in self._shards.values():
            if (
                not shard.completed
                and shard.assigned_to is not None
                and now >= shard.lease_expires_at
            ):
                console.warn(
                    f"Lease expired for shard {shard.shard_id} (worker={shard.assigned_to}); requeueing.",
                    component="lan",
                )
                shard.assigned_to = None
                shard.lease_expires_at = 0.0
                self._pending.append(shard.shard_id)

    def acquire(self, worker_id: str, preferred_size: Optional[int] = None) -> Optional[_Shard]:
        """Lease the next pending (or expired) shard to ``worker_id``.

        When ``adaptive=True``, carves dynamic shard sizes proportional to worker
        speed so fast GPUs take larger chunks while slow CPUs avoid straggler stalls.
        """
        with self._lock:
            now = self._clock()
            self._reclaim_expired_locked(now)
            if self._pending:
                shard_id = self._pending.popleft()
                shard = self._shards[shard_id]
                shard.assigned_to = worker_id
                shard.lease_expires_at = now + self._lease_seconds
                return dataclasses.replace(shard)
            if self._adaptive and self._remaining_unassigned > 0:
                req_size = preferred_size if (preferred_size and preferred_size > 0) else self._shard_size
                count = min(int(req_size), self._remaining_unassigned)
                shard_id = self._next_shard_id
                self._next_shard_id += 1
                self._remaining_unassigned -= count
                seed = (self._base_seed + shard_id) if self._base_seed is not None else None
                shard = _Shard(
                    shard_id=shard_id,
                    num_samples=count,
                    seed=seed,
                    assigned_to=worker_id,
                    lease_expires_at=now + self._lease_seconds,
                )
                self._shards[shard_id] = shard
                return dataclasses.replace(shard)
            return None

    def complete(self, shard_id: int, sample_count: int) -> bool:
        """Mark ``shard_id`` completed. Returns False if duplicate or invalid count."""
        with self._lock:
            shard = self._shards.get(shard_id)
            if shard is None:
                raise KeyError(f"Unknown shard_id: {shard_id}")
            if shard.completed:
                return False
            if sample_count != shard.num_samples:
                raise ValueError(
                    f"Shard {shard_id} expected {shard.num_samples} samples, got {sample_count}."
                )
            shard.completed = True
            shard.assigned_to = None
            shard.lease_expires_at = 0.0
            self._completed_samples += sample_count
            self._completed_count += 1
            return True

    def release(self, shard_id: int) -> None:
        """Return an uncompleted shard to the queue immediately."""
        with self._lock:
            shard = self._shards.get(shard_id)
            if shard is None or shard.completed:
                return
            if shard.assigned_to is not None:
                shard.assigned_to = None
                shard.lease_expires_at = 0.0
                self._pending.appendleft(shard_id)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            now = self._clock()
            self._reclaim_expired_locked(now)
            in_flight = sum(
                1 for s in self._shards.values() if not s.completed and s.assigned_to is not None
            )
            return {
                "total_samples": self._total_samples,
                "completed_samples": self._completed_samples,
                "total_shards": len(self._shards),
                "completed_shards": self._completed_count,
                "pending_shards": len(self._pending),
                "in_flight_shards": in_flight,
                "done": self._completed_samples >= self._total_samples,
            }

    @property
    def is_done(self) -> bool:
        with self._lock:
            return self._completed_samples >= self._total_samples


class SamplingCoordinatorServer:
    """HTTP LAN coordinator that distributes sampling shards and streams results to disk."""

    def __init__(
        self,
        output_path: str,
        total_samples: int,
        seq_length: int,
        layer_dim: int,
        batch_size: int,
        shard_size: int = DEFAULT_SHARD_SIZE,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        host: str = DEFAULT_LAN_HOST,
        port: int = DEFAULT_LAN_PORT,
        auth_token: Optional[str] = None,
        append: bool = False,
        base_seed: Optional[int] = None,
        max_payload_bytes: int = DEFAULT_MAX_TENSOR_BYTES,
        clock: Callable[[], float] = time.monotonic,
        adaptive_shards: bool = False,
    ):
        if seq_length <= 0 or layer_dim <= 0 or batch_size <= 0:
            raise ValueError("seq_length, layer_dim, and batch_size must be positive.")

        self.job_id = uuid.uuid4().hex
        self.output_path = output_path
        self.seq_length = seq_length
        self.layer_dim = layer_dim
        self.batch_size = batch_size
        self.shard_size = shard_size
        self.adaptive_shards = bool(adaptive_shards)
        self.auth_token = _normalize_token(auth_token)
        self.max_payload_bytes = max_payload_bytes
        self.queue = ShardQueue(
            total_samples=total_samples,
            shard_size=shard_size,
            lease_seconds=lease_seconds,
            base_seed=base_seed,
            clock=clock,
            adaptive=adaptive_shards,
        )

        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)
        self._file_lock = threading.Lock()
        self._out_file = open(output_path, "a" if append else "w", encoding="utf-8")
        self._done_event = threading.Event()
        self._workers: Dict[str, float] = {}
        self._worker_rates: Dict[str, float] = {}
        self._workers_lock = threading.Lock()

        coordinator = self

        class Handler(_BaseJSONHandler):
            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/health":
                    self._send_json(200, {"status": "ok", "mode": "sample", "job_id": coordinator.job_id})
                    return
                if not self._authorize():
                    return
                if parsed.path == "/status":
                    st = coordinator.queue.status()
                    with coordinator._workers_lock:
                        st["workers_seen"] = len(coordinator._workers)
                        st["worker_rates"] = dict(coordinator._worker_rates)
                        st["total_samples_per_sec"] = sum(coordinator._worker_rates.values())
                    st["job_id"] = coordinator.job_id
                    self._send_json(200, st)
                elif parsed.path == "/task":
                    qs = urllib.parse.parse_qs(parsed.query)
                    worker_id = qs.get("worker_id", ["anon"])[0]
                    is_new = coordinator._mark_worker(worker_id)
                    if is_new:
                        console.info(f"Worker joined sampling job: {worker_id}", component="lan")
                    preferred = coordinator.recommend_shard_size(worker_id)
                    shard = coordinator.queue.acquire(worker_id, preferred_size=preferred)
                    if shard is None:
                        st = coordinator.queue.status()
                        self._send_json(200, {"done": st["done"], "task": None})
                    else:
                        console.debug(
                            f"Assigned shard {shard.shard_id} ({shard.num_samples:,} samples) -> {worker_id}",
                            component="lan",
                        )
                        self._send_json(
                            200,
                            {
                                "done": False,
                                "task": {
                                    "job_id": coordinator.job_id,
                                    "shard_id": shard.shard_id,
                                    "num_samples": shard.num_samples,
                                    "batch_size": coordinator.batch_size,
                                    "seq_length": coordinator.seq_length,
                                    "layer_dim": coordinator.layer_dim,
                                    "seed": shard.seed,
                                },
                            },
                        )
                else:
                    self._send_json(404, {"error": "Not found."})

            def do_POST(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if not self._authorize():
                    return
                if parsed.path == "/result":
                    qs = urllib.parse.parse_qs(parsed.query)
                    try:
                        shard_id = int(qs["shard_id"][0])
                    except (KeyError, ValueError):
                        self._send_json(400, {"error": "Missing or invalid shard_id."})
                        return
                    body = self._read_body(coordinator.max_payload_bytes)
                    if body is None:
                        return
                    try:
                        text = body.decode("utf-8")
                    except UnicodeDecodeError:
                        self._send_json(400, {"error": "Result body must be valid UTF-8."})
                        return
                    # Use split('\n') + optional X-Sample-Count so empty lines and Unicode separators
                    # are preserved 1:1 instead of being altered by splitlines().
                    declared_count = self.headers.get("X-Sample-Count")
                    if declared_count is not None:
                        try:
                            expected_n = int(declared_count)
                        except ValueError:
                            self._send_json(400, {"error": "Invalid X-Sample-Count header."})
                            return
                        lines = [] if (expected_n == 0 and text == "") else text.split("\n")
                    else:
                        lines = [] if text == "" else text.split("\n")
                    try:
                        accepted = coordinator.submit_result(shard_id, lines)
                    except KeyError as exc:
                        self._send_json(404, {"error": str(exc)})
                        return
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    worker_id = qs.get("worker_id", [None])[0]
                    raw_rate = self.headers.get("X-Throughput")
                    if worker_id and raw_rate:
                        try:
                            coordinator.record_worker_rate(worker_id, float(raw_rate))
                        except ValueError:
                            pass
                    self._send_json(
                        200,
                        {"accepted": accepted, "done": coordinator.queue.is_done},
                    )
                elif parsed.path == "/release":
                    qs = urllib.parse.parse_qs(parsed.query)
                    try:
                        shard_id = int(qs["shard_id"][0])
                    except (KeyError, ValueError):
                        self._send_json(400, {"error": "Missing or invalid shard_id."})
                        return
                    coordinator.queue.release(shard_id)
                    self._send_json(200, {"released": True})
                else:
                    self._send_json(404, {"error": "Not found."})

        self._server = _QuietThreadingHTTPServer((host, port), Handler)
        self._server.auth_token = self.auth_token  # type: ignore[attr-defined]
        self._thread: Optional[threading.Thread] = None

    def _mark_worker(self, worker_id: str) -> bool:
        with self._workers_lock:
            is_new = worker_id not in self._workers
            self._workers[worker_id] = time.monotonic()
            return is_new

    def record_worker_rate(self, worker_id: str, samples_per_sec: float) -> None:
        """Update smoothed throughput estimate (EMA) for adaptive shard sizing."""
        if not math.isfinite(samples_per_sec) or samples_per_sec <= 0:
            return
        with self._workers_lock:
            prev = self._worker_rates.get(worker_id)
            self._worker_rates[worker_id] = (
                samples_per_sec if prev is None else (0.6 * samples_per_sec + 0.4 * prev)
            )

    def recommend_shard_size(self, worker_id: str) -> int:
        """Scale shard size relative to cluster mean speed, clamped to [0.25x, 4x] base."""
        if not self.adaptive_shards:
            return self.shard_size
        with self._workers_lock:
            rate = self._worker_rates.get(worker_id)
            if rate is None or not self._worker_rates:
                return self.shard_size
            mean_rate = sum(self._worker_rates.values()) / len(self._worker_rates)
        if mean_rate <= 0:
            return self.shard_size
        ratio = max(0.25, min(4.0, rate / mean_rate))
        scaled = int(round(self.shard_size * ratio))
        # Round to a multiple of batch_size so workers execute full efficient batches.
        if self.batch_size > 0 and scaled > self.batch_size:
            scaled = max(self.batch_size, (scaled // self.batch_size) * self.batch_size)
        return max(1, scaled)

    @property
    def address(self) -> Tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    @property
    def url(self) -> str:
        host, port = self.address
        display_host = "127.0.0.1" if host == "0.0.0.0" else host
        return f"http://{display_host}:{port}"

    def submit_result(self, shard_id: int, lines: Sequence[str]) -> bool:
        """Validate and stream a completed shard directly to disk."""
        accepted = self.queue.complete(shard_id, len(lines))
        if accepted:
            payload = "\n".join(lines) + "\n"
            with self._file_lock:
                self._out_file.write(payload)
                self._out_file.flush()
            if self.queue.is_done:
                self._done_event.set()
        return accepted

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def wait_until_done(self, timeout: Optional[float] = None) -> bool:
        return self._done_event.wait(timeout=timeout)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        with self._file_lock:
            if not self._out_file.closed:
                self._out_file.close()

    def __enter__(self) -> "SamplingCoordinatorServer":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class SamplingWorkerClient:
    """Pull-based LAN sampling worker client."""

    def __init__(
        self,
        coordinator_url: str,
        auth_token: Optional[str] = None,
        worker_id: Optional[str] = None,
        timeout: float = 60.0,
        poll_interval: float = 1.0,
    ):
        self.coordinator_url = coordinator_url.rstrip("/")
        self.auth_token = _normalize_token(auth_token)
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self.timeout = timeout
        self.poll_interval = poll_interval

    def fetch_task(self) -> Tuple[bool, Optional[Dict[str, Any]]]:
        qs = urllib.parse.urlencode({"worker_id": self.worker_id})
        status, _hdrs, body = _http_request(
            self.coordinator_url, "GET", f"/task?{qs}", token=self.auth_token, timeout=self.timeout
        )
        if status != 200:
            raise RuntimeError(f"GET /task failed ({status}): {body.decode('utf-8', 'replace')}")
        data = json.loads(body.decode("utf-8"))
        return bool(data.get("done")), data.get("task")

    def submit_result(
        self, shard_id: int, lines: Sequence[str], throughput: Optional[float] = None
    ) -> Dict[str, Any]:
        qs = urllib.parse.urlencode({"shard_id": shard_id, "worker_id": self.worker_id})
        payload = "\n".join(lines).encode("utf-8")
        extra_headers = {"X-Sample-Count": str(len(lines))}
        if throughput is not None and math.isfinite(throughput) and throughput > 0:
            extra_headers["X-Throughput"] = f"{throughput:.2f}"
        status, _hdrs, body = _http_request(
            self.coordinator_url,
            "POST",
            f"/result?{qs}",
            body=payload,
            content_type="text/plain; charset=utf-8",
            token=self.auth_token,
            timeout=self.timeout,
            extra_headers=extra_headers,
        )
        if status != 200:
            raise RuntimeError(f"POST /result failed ({status}): {body.decode('utf-8', 'replace')}")
        return json.loads(body.decode("utf-8"))

    def release_shard(self, shard_id: int) -> None:
        """Best-effort release of an uncompleted shard so another worker can take it."""
        qs = urllib.parse.urlencode({"shard_id": shard_id})
        try:
            _http_request(
                self.coordinator_url,
                "POST",
                f"/release?{qs}",
                body=b"",
                token=self.auth_token,
                timeout=min(self.timeout, 10.0),
            )
        except (urllib.error.URLError, OSError):
            pass

    def run(
        self,
        generator_fn: Callable[[Dict[str, Any]], Sequence[str]],
        stop_event: Optional[threading.Event] = None,
        submit_retries: int = 2,
    ) -> int:
        """Continuously fetch shards, invoke ``generator_fn(task)``, and submit results."""
        total_generated = 0
        while stop_event is None or not stop_event.is_set():
            try:
                done, task = self.fetch_task()
            except (urllib.error.URLError, RuntimeError, OSError) as exc:
                console.warn(
                    f"Coordinator unreachable ({exc}); retrying in {self.poll_interval:.1f}s...",
                    component="worker",
                )
                if stop_event is not None and stop_event.wait(self.poll_interval):
                    break
                if stop_event is None:
                    time.sleep(self.poll_interval)
                continue

            if done:
                console.ok("Coordinator signaled job complete.", component="worker")
                break
            if task is None:
                console.debug("No shards available right now; waiting...", component="worker")
                if stop_event is not None and stop_event.wait(self.poll_interval):
                    break
                if stop_event is None:
                    time.sleep(self.poll_interval)
                continue

            shard_id = task["shard_id"]
            console.task(
                f"Generating shard #{shard_id} ({task['num_samples']:,} samples)...",
                component="worker",
            )
            t_gen = time.monotonic()
            try:
                lines = list(generator_fn(task))
            except Exception:
                self.release_shard(shard_id)
                raise
            elapsed_gen = max(1e-6, time.monotonic() - t_gen)
            rate = len(lines) / elapsed_gen

            submitted = False
            for attempt in range(submit_retries + 1):
                try:
                    self.submit_result(shard_id, lines, throughput=rate)
                    submitted = True
                    break
                except (urllib.error.URLError, RuntimeError, OSError) as exc:
                    if attempt < submit_retries:
                        console.warn(
                            f"Failed submitting shard #{shard_id} ({exc}); retrying "
                            f"({attempt + 1}/{submit_retries})...",
                            component="worker",
                        )
                        time.sleep(self.poll_interval)
                    else:
                        console.error(
                            f"Giving up on shard #{shard_id} after {submit_retries + 1} attempts; releasing.",
                            component="worker",
                        )
                        self.release_shard(shard_id)
            if not submitted:
                continue

            total_generated += len(lines)
            console.ok(
                f"Submitted shard #{shard_id} ({len(lines):,} samples; total={total_generated:,})",
                component="worker",
            )
        return total_generated


# ---------------------------------------------------------------------------
# Distributed Training (synchronous weighted gradient aggregation over LAN)
# ---------------------------------------------------------------------------


class GradientAggregator:
    """Exact weighted accumulator for synchronous data-parallel gradient steps."""

    def __init__(self, min_submissions: int = 1, start_step: int = 0):
        if min_submissions <= 0:
            raise ValueError(f"min_submissions must be positive (got {min_submissions}).")
        if start_step < 0:
            raise ValueError(f"start_step must be >= 0 (got {start_step}).")
        self.min_submissions = min_submissions
        self._step = int(start_step)
        self._lock = threading.Lock()
        self._submissions: Dict[str, Tuple[int, float, List[Tuple[str, np.ndarray]]]] = {}

    @property
    def step(self) -> int:
        with self._lock:
            return self._step

    def add(
        self,
        worker_id: str,
        step: int,
        sample_count: int,
        disc_cost: float,
        grads: Sequence[Tuple[str, np.ndarray]],
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Record a worker's gradients for ``step``.

        Returns ``(ready, aggregated_or_none)``. When ``ready`` is True, the caller
        receives the weighted-averaged gradients and mean ``disc_cost``, and the
        internal step counter advances atomically.
        """
        if sample_count <= 0:
            raise ValueError(f"sample_count must be positive (got {sample_count}).")
        if not math.isfinite(disc_cost):
            raise ValueError(f"disc_cost must be finite (got {disc_cost}).")

        with self._lock:
            if step != self._step:
                raise RuntimeError(f"Stale or future step {step}; current step is {self._step}.")
            if worker_id in self._submissions:
                raise RuntimeError(
                    f"Worker {worker_id!r} already submitted gradients for step {step}."
                )

            validated: List[Tuple[str, np.ndarray]] = []
            for name, arr in grads:
                np_arr = np.asarray(arr, dtype=np.float32)
                if not np.all(np.isfinite(np_arr)):
                    raise ValueError(f"Non-finite gradient for {name!r}.")
                validated.append((name, np_arr))

            self._submissions[worker_id] = (sample_count, float(disc_cost), validated)
            if len(self._submissions) < self.min_submissions:
                return False, None

            total_samples = float(sum(item[0] for item in self._submissions.values()))
            mean_disc_cost = sum(
                (item[0] / total_samples) * item[1] for item in self._submissions.values()
            )
            first_grads = next(iter(self._submissions.values()))[2]
            names = [name for name, _ in first_grads]
            sums = [np.zeros_like(arr, dtype=np.float64) for _, arr in first_grads]

            for count, _cost, w_grads in self._submissions.values():
                if [n for n, _ in w_grads] != names:
                    raise ValueError("Gradient names mismatch across workers.")
                weight = count / total_samples
                for idx, (_n, arr) in enumerate(w_grads):
                    if arr.shape != sums[idx].shape:
                        raise ValueError(f"Gradient shape mismatch for {names[idx]!r}.")
                    sums[idx] += weight * arr

            avg_grads = [(name, s.astype(np.float32)) for name, s in zip(names, sums)]
            finished_step = self._step
            self._step += 1
            self._submissions.clear()
            return True, {
                "step": finished_step,
                "total_samples": int(total_samples),
                "disc_cost": float(mean_disc_cost),
                "grads": avg_grads,
                "num_workers": self.min_submissions,
            }


class TrainingCoordinatorServer:
    """HTTP LAN coordinator for synchronous parameter-server PassGAN training."""

    def __init__(
        self,
        config: Dict[str, Any],
        batch_provider: Callable[[int, int], np.ndarray],
        get_weights: Callable[[], Sequence[Tuple[str, np.ndarray]]],
        apply_step: Callable[[Dict[str, Any]], None],
        total_iters: int,
        min_workers: int = 1,
        host: str = DEFAULT_LAN_HOST,
        port: int = DEFAULT_LAN_PORT,
        auth_token: Optional[str] = None,
        max_payload_bytes: int = DEFAULT_MAX_TENSOR_BYTES,
        start_step: int = 0,
        compress: bool = False,
    ):
        if total_iters <= 0:
            raise ValueError(f"total_iters must be positive (got {total_iters}).")
        if min_workers <= 0:
            raise ValueError(f"min_workers must be positive (got {min_workers}).")
        if start_step < 0:
            raise ValueError(f"start_step must be >= 0 (got {start_step}).")

        self.job_id = uuid.uuid4().hex
        self.config = dict(config)
        self.total_iters = total_iters
        self.compress = bool(compress)
        self.auth_token = _normalize_token(auth_token)
        self.max_payload_bytes = max_payload_bytes

        self._batch_provider = batch_provider
        self._get_weights = get_weights
        self._apply_step = apply_step
        self._aggregator = GradientAggregator(
            min_submissions=min_workers, start_step=start_step
        )
        self._state_lock = threading.Lock()
        self._model_version = 1
        self._cached_weights_frame: Optional[bytes] = None
        self._workers: Dict[str, Dict[str, Any]] = {}
        self._done_event = threading.Event()

        coordinator = self

        class Handler(_BaseJSONHandler):
            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/health":
                    self._send_json(200, {"status": "ok", "mode": "train", "job_id": coordinator.job_id})
                    return
                if not self._authorize():
                    return
                if parsed.path == "/train/status":
                    self._send_json(200, coordinator.status())
                elif parsed.path == "/train/weights":
                    frame = coordinator._get_weights_frame()
                    self._send_bytes(
                        200,
                        "application/octet-stream",
                        frame,
                        {"X-Model-Version": str(coordinator.model_version)},
                    )
                elif parsed.path == "/train/task":
                    qs = urllib.parse.parse_qs(parsed.query)
                    worker_id = qs.get("worker_id", [""])[0]
                    try:
                        have_version = int(qs.get("have_version", ["0"])[0])
                    except ValueError:
                        self._send_json(400, {"error": "Invalid have_version."})
                        return
                    if not worker_id:
                        self._send_json(400, {"error": "Missing worker_id."})
                        return
                    meta, payload = coordinator.get_task(worker_id, have_version)
                    headers = {
                        "X-Task-Meta": json.dumps(meta),
                        "X-Model-Version": str(meta["model_version"]),
                    }
                    self._send_bytes(200, "application/octet-stream", payload, headers)
                else:
                    self._send_json(404, {"error": "Not found."})

            def do_POST(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if not self._authorize():
                    return
                if parsed.path == "/train/register":
                    body = self._read_body(DEFAULT_MAX_CONTROL_BYTES)
                    if body is None:
                        return
                    try:
                        req = json.loads(body.decode("utf-8")) if body else {}
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                        return
                    resp = coordinator.register_worker(
                        worker_id=req.get("worker_id"),
                        weight=float(req.get("weight", 1.0)),
                        device_summary=str(req.get("device_summary", "unknown")),
                    )
                    self._send_json(200, resp)
                elif parsed.path == "/train/grads":
                    qs = urllib.parse.parse_qs(parsed.query)
                    try:
                        worker_id = qs["worker_id"][0]
                        step = int(qs["step"][0])
                        sample_count = int(qs["sample_count"][0])
                        disc_cost = float(qs["disc_cost"][0])
                    except (KeyError, ValueError):
                        self._send_json(400, {"error": "Missing or invalid query parameters."})
                        return
                    body = self._read_body(coordinator.max_payload_bytes)
                    if body is None:
                        return
                    try:
                        grads = unpack_arrays(
                            body,
                            require_finite=True,
                            max_payload_bytes=coordinator.max_payload_bytes,
                        )
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    try:
                        ready, step_info = coordinator.submit_grads(
                            worker_id, step, sample_count, disc_cost, grads
                        )
                    except RuntimeError as exc:
                        self._send_json(409, {"error": str(exc), "step": coordinator.step})
                        return
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    self._send_json(
                        200,
                        {
                            "accepted": True,
                            "step_completed": ready,
                            "next_step": coordinator.step,
                            "model_version": coordinator.model_version,
                            "done": coordinator.is_done,
                            "disc_cost": step_info["disc_cost"] if step_info else None,
                        },
                    )
                else:
                    self._send_json(404, {"error": "Not found."})

        self._server = _QuietThreadingHTTPServer((host, port), Handler)
        self._server.auth_token = self.auth_token  # type: ignore[attr-defined]
        self._thread: Optional[threading.Thread] = None

    @property
    def address(self) -> Tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    @property
    def url(self) -> str:
        host, port = self.address
        display_host = "127.0.0.1" if host == "0.0.0.0" else host
        return f"http://{display_host}:{port}"

    @property
    def step(self) -> int:
        return self._aggregator.step

    @property
    def model_version(self) -> int:
        with self._state_lock:
            return self._model_version

    @property
    def is_done(self) -> bool:
        return self._aggregator.step >= self.total_iters

    def status(self) -> Dict[str, Any]:
        with self._state_lock:
            return {
                "job_id": self.job_id,
                "step": self._aggregator.step,
                "total_iters": self.total_iters,
                "model_version": self._model_version,
                "done": self._aggregator.step >= self.total_iters,
                "active_workers": len(self._workers),
                "config": dict(self.config),
            }

    def register_worker(
        self,
        worker_id: Optional[str] = None,
        weight: float = 1.0,
        device_summary: str = "unknown",
    ) -> Dict[str, Any]:
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Worker weight must be finite and > 0 (got {weight}).")
        wid = worker_id or f"train-worker-{uuid.uuid4().hex[:8]}"
        with self._state_lock:
            self._workers[wid] = {
                "weight": float(weight),
                "device_summary": device_summary,
                "last_seen": time.monotonic(),
            }
        console.info(
            f"Training worker registered: {wid} (weight={weight:g}, {device_summary})",
            component="lan",
        )
        return {
            "worker_id": wid,
            "job_id": self.job_id,
            "config": dict(self.config),
            "model_version": self.model_version,
            "step": self.step,
            "total_iters": self.total_iters,
        }

    def _get_weights_frame(self) -> bytes:
        with self._state_lock:
            if self._cached_weights_frame is None:
                weights = self._get_weights()
                self._cached_weights_frame = pack_arrays(
                    weights,
                    compress=self.compress,
                    require_finite=True,
                    max_payload_bytes=self.max_payload_bytes,
                )
            return self._cached_weights_frame

    def get_task(self, worker_id: str, have_version: int) -> Tuple[Dict[str, Any], bytes]:
        step = self.step
        done = step >= self.total_iters
        with self._state_lock:
            if worker_id not in self._workers:
                self._workers[worker_id] = {
                    "weight": 1.0,
                    "device_summary": "unknown",
                    "last_seen": time.monotonic(),
                }
            else:
                self._workers[worker_id]["last_seen"] = time.monotonic()
            version = self._model_version

        if done:
            return {"done": True, "step": step, "model_version": version}, b""

        critic_iters = int(self.config.get("critic_iters", 10))
        batch_size = int(self.config["batch_size"])
        batches = np.asarray(self._batch_provider(critic_iters, batch_size), dtype=np.int32)
        payload_items: List[Tuple[str, np.ndarray]] = [("critic_batches", batches)]

        include_weights = have_version < version
        if include_weights:
            weights = self._get_weights()
            for name, arr in weights:
                payload_items.append((f"w:{name}", np.asarray(arr, dtype=np.float32)))

        payload = pack_arrays(
            payload_items, compress=self.compress, max_payload_bytes=self.max_payload_bytes
        )
        meta = {
            "done": False,
            "step": step,
            "model_version": version,
            "include_weights": include_weights,
            "sample_count": int(batch_size),
            "critic_iters": int(critic_iters),
        }
        return meta, payload

    def submit_grads(
        self,
        worker_id: str,
        step: int,
        sample_count: int,
        disc_cost: float,
        grads: Sequence[Tuple[str, np.ndarray]],
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        ready, info = self._aggregator.add(worker_id, step, sample_count, disc_cost, grads)
        if ready and info is not None:
            self._apply_step(info)
            with self._state_lock:
                self._model_version += 1
                self._cached_weights_frame = None
            if self.is_done:
                self._done_event.set()
        return ready, info

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def wait_until_done(self, timeout: Optional[float] = None) -> bool:
        return self._done_event.wait(timeout=timeout)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> "TrainingCoordinatorServer":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class TrainingWorkerClient:
    """Client used by LAN training workers to register, fetch batches, and post gradients."""

    def __init__(
        self,
        coordinator_url: str,
        auth_token: Optional[str] = None,
        worker_id: Optional[str] = None,
        weight: float = 1.0,
        device_summary: str = "cpu",
        timeout: float = 120.0,
        poll_interval: float = 0.5,
    ):
        self.coordinator_url = coordinator_url.rstrip("/")
        self.auth_token = _normalize_token(auth_token)
        self.worker_id = worker_id or f"train-{uuid.uuid4().hex[:8]}"
        self.weight = float(weight)
        self.device_summary = device_summary
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.have_version = 0

    def register(self) -> Dict[str, Any]:
        payload = json.dumps(
            {
                "worker_id": self.worker_id,
                "weight": self.weight,
                "device_summary": self.device_summary,
            }
        ).encode("utf-8")
        status, _hdrs, body = _http_request(
            self.coordinator_url,
            "POST",
            "/train/register",
            body=payload,
            content_type="application/json",
            token=self.auth_token,
            timeout=self.timeout,
        )
        if status != 200:
            raise RuntimeError(f"POST /train/register failed ({status}): {body.decode('utf-8', 'replace')}")
        return json.loads(body.decode("utf-8"))

    def fetch_task(
        self,
    ) -> Tuple[Dict[str, Any], Optional[np.ndarray], Optional[List[Tuple[str, np.ndarray]]]]:
        qs = urllib.parse.urlencode(
            {"worker_id": self.worker_id, "have_version": self.have_version}
        )
        status, hdrs, body = _http_request(
            self.coordinator_url,
            "GET",
            f"/train/task?{qs}",
            token=self.auth_token,
            timeout=self.timeout,
        )
        if status != 200:
            raise RuntimeError(f"GET /train/task failed ({status}): {body.decode('utf-8', 'replace')}")
        meta = json.loads(hdrs.get("X-Task-Meta", "{}"))
        if meta.get("done"):
            return meta, None, None
        items = unpack_arrays(body)
        batches: Optional[np.ndarray] = None
        weights: List[Tuple[str, np.ndarray]] = []
        for name, arr in items:
            if name == "critic_batches":
                batches = arr
            elif name.startswith("w:"):
                weights.append((name[2:], arr))
        if weights:
            self.have_version = int(meta["model_version"])
        return meta, batches, weights or None

    def submit_grads(
        self,
        step: int,
        sample_count: int,
        disc_cost: float,
        grads: Sequence[Tuple[str, np.ndarray]],
    ) -> Tuple[int, Dict[str, Any]]:
        qs = urllib.parse.urlencode(
            {
                "worker_id": self.worker_id,
                "step": step,
                "sample_count": sample_count,
                "disc_cost": f"{disc_cost:.8f}",
            }
        )
        payload = pack_arrays(grads, require_finite=True)
        status, _hdrs, body = _http_request(
            self.coordinator_url,
            "POST",
            f"/train/grads?{qs}",
            body=payload,
            content_type="application/octet-stream",
            token=self.auth_token,
            timeout=self.timeout,
        )
        data = json.loads(body.decode("utf-8", "replace") or "{}")
        return status, data


# ---------------------------------------------------------------------------
# Shared CLI flags
# ---------------------------------------------------------------------------


def add_lan_coordinator_args(
    parser: argparse.ArgumentParser, include_sampling: bool = False, include_training: bool = False
) -> None:
    """Register shared LAN coordinator options on ``parser``."""
    group = parser.add_argument_group("distributed LAN coordinator")
    group.add_argument(
        "--lan-coordinator",
        action="store_true",
        dest="lan_coordinator",
        help="Run as a LAN coordinator serving tasks to remote workers.",
    )
    group.add_argument(
        "--lan-host",
        default=DEFAULT_LAN_HOST,
        dest="lan_host",
        help=f"Coordinator bind address (default: {DEFAULT_LAN_HOST}; use 0.0.0.0 for LAN).",
    )
    group.add_argument(
        "--lan-port",
        type=int,
        default=DEFAULT_LAN_PORT,
        dest="lan_port",
        help=f"Coordinator TCP port (default: {DEFAULT_LAN_PORT}).",
    )
    group.add_argument(
        "--lan-token",
        default=os.environ.get(ENV_LAN_TOKEN),
        dest="lan_token",
        help=f"Optional Bearer auth token (or set {ENV_LAN_TOKEN} env var).",
    )
    group.add_argument(
        "--no-lan-include-local",
        action="store_true",
        dest="no_lan_include_local",
        help="Do not execute work locally on the coordinator (remote workers only).",
    )
    if include_sampling:
        group.add_argument(
            "--lan-shard-size",
            type=int,
            default=DEFAULT_SHARD_SIZE,
            dest="lan_shard_size",
            help=f"Samples per shard handed to workers (default: {DEFAULT_SHARD_SIZE}).",
        )
        group.add_argument(
            "--lan-lease-seconds",
            type=float,
            default=DEFAULT_LEASE_SECONDS,
            dest="lan_lease_seconds",
            help=f"Seconds before an uncompleted shard is reassigned (default: {DEFAULT_LEASE_SECONDS:g}).",
        )
        group.add_argument(
            "--lan-adaptive-shards",
            action="store_true",
            dest="lan_adaptive_shards",
            help="Dynamically size sampling shards based on each worker's measured throughput.",
        )
    if include_training:
        group.add_argument(
            "--lan-min-workers",
            type=int,
            default=1,
            dest="lan_min_workers",
            help="Number of worker gradient submissions aggregated per step (default: 1).",
        )
        group.add_argument(
            "--lan-compress",
            action="store_true",
            dest="lan_compress",
            help="Compress LAN weight/gradient binary frames with zlib (helps slower links).",
        )


def validate_lan_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate LAN coordinator CLI flags."""
    if not getattr(args, "lan_coordinator", False):
        return
    port = getattr(args, "lan_port", DEFAULT_LAN_PORT)
    if not (0 <= port <= 65535):
        parser.error("--lan-port must be between 0 and 65535.")
    if hasattr(args, "lan_shard_size") and args.lan_shard_size <= 0:
        parser.error("--lan-shard-size must be a positive integer.")
    if hasattr(args, "lan_lease_seconds") and (
        not math.isfinite(args.lan_lease_seconds) or args.lan_lease_seconds <= 0
    ):
        parser.error("--lan-lease-seconds must be a finite positive number.")
    if hasattr(args, "lan_min_workers") and args.lan_min_workers <= 0:
        parser.error("--lan-min-workers must be a positive integer.")
