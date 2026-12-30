"""Hardware discovery, device planning, memory guards, and multi-device TF graph builders.

Keeps ``models.py`` untouched so existing PassGAN checkpoints remain 100% compatible.
Supports single/multi-GPU, single/multi-CPU, and combined CPU+GPU (``all``) execution.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import shutil
import subprocess
import warnings
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

import console
import models
import tflib as lib
import tflib.ops.conv1d as conv1d

VALID_DEVICE_MODES = ("auto", "cpu", "gpu", "multi-cpu", "multi-gpu", "all")
_VAR_OP_TYPES = frozenset({"Variable", "VariableV2", "AutoReloadVariable", "VarHandleOp"})


@dataclasses.dataclass(frozen=True)
class DeviceSpec:
    """Logical TensorFlow device target and its relative batch weight."""

    name: str
    kind: str  # "GPU" or "CPU"
    weight: float = 1.0


@dataclasses.dataclass(frozen=True)
class HardwareInfo:
    """Detected local CPU, GPU, VRAM, and RAM information."""

    cpu_count: int
    gpus: Tuple[str, ...]
    total_ram_bytes: Optional[int] = None
    available_ram_bytes: Optional[int] = None
    gpu_memory_total_bytes: Tuple[Optional[int], ...] = ()
    gpu_memory_free_bytes: Tuple[Optional[int], ...] = ()
    gpu_names: Tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ComputeConfig:
    """User-configurable compute placement, threading, and memory options."""

    mode: str = "auto"
    num_gpus: Optional[int] = None
    num_cpus: Optional[int] = None
    cpu_threads: Optional[int] = None
    inter_op_threads: Optional[int] = None
    gpu_weight: float = 1.0
    cpu_weight: float = 0.25
    gpu_memory_growth: bool = True
    gpu_memory_fraction: Optional[float] = None
    fast_gpu_conv: bool = True
    xla_jit: bool = False
    tf32: bool = True
    pack_gradients: bool = True


@dataclasses.dataclass(frozen=True)
class DevicePlan:
    """Concrete multi-device execution plan derived from hardware and config."""

    mode: str
    devices: Tuple[DeviceSpec, ...]
    ps_device: str
    tf_cpu_device_count: Optional[int]
    tf_gpu_device_count: Optional[int]
    intra_op_threads: int
    inter_op_threads: int

    @property
    def use_multi_device(self) -> bool:
        return len(self.devices) > 1

    @property
    def num_gpus(self) -> int:
        return sum(1 for d in self.devices if d.kind == "GPU")

    @property
    def num_cpus(self) -> int:
        return sum(1 for d in self.devices if d.kind == "CPU")

    @property
    def weights(self) -> Tuple[float, ...]:
        return tuple(d.weight for d in self.devices)

    def summary(self) -> str:
        devs = ", ".join(f"{d.name}(w={d.weight:g})" for d in self.devices)
        return (
            f"mode={self.mode} devices=[{devs}] ps={self.ps_device} "
            f"threads(intra={self.intra_op_threads}, inter={self.inter_op_threads})"
        )


def _read_linux_meminfo(path: str = "/proc/meminfo") -> Tuple[Optional[int], Optional[int]]:
    """Parse MemTotal and MemAvailable in bytes from /proc/meminfo if available."""
    if not os.path.isfile(path):
        return None, None
    total_kb: Optional[int] = None
    avail_kb: Optional[int] = None
    try:
        with open(path, "r", encoding="ascii", errors="ignore") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        total_kb = int(parts[1])
                elif line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail_kb = int(parts[1])
                if total_kb is not None and avail_kb is not None:
                    break
    except (OSError, ValueError):
        return None, None
    total = total_kb * 1024 if total_kb is not None else None
    avail = avail_kb * 1024 if avail_kb is not None else None
    return total, avail


def parse_nvidia_smi_csv(
    csv_text: str,
) -> Tuple[Tuple[str, ...], Tuple[Optional[int], ...], Tuple[Optional[int], ...]]:
    """Parse ``nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits``."""
    names: List[str] = []
    totals: List[Optional[int]] = []
    frees: List[Optional[int]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        name = parts[0] or "GPU"
        try:
            total_b: Optional[int] = int(float(parts[1]) * 1024 * 1024)
        except ValueError:
            total_b = None
        try:
            free_b: Optional[int] = int(float(parts[2]) * 1024 * 1024)
        except ValueError:
            free_b = None
        names.append(name)
        totals.append(total_b)
        frees.append(free_b)
    return tuple(names), tuple(totals), tuple(frees)


def _query_nvidia_smi() -> Tuple[Tuple[str, ...], Tuple[Optional[int], ...], Tuple[Optional[int], ...]]:
    """Query GPU names and total/free VRAM via nvidia-smi without a shell."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return (), (), ()
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return (), (), ()
    if proc.returncode != 0 or not proc.stdout.strip():
        return (), (), ()
    return parse_nvidia_smi_csv(proc.stdout)


def _detect_tf_gpus() -> Tuple[str, ...]:
    """Return physical GPU names reported by TensorFlow, or () if unavailable."""
    try:
        import tensorflow as tf

        physical = tf.config.list_physical_devices("GPU")
        return tuple(dev.name for dev in physical)
    except Exception:
        return ()


def detect_hardware(
    gpu_detector: Optional[Callable[[], Sequence[str]]] = None,
    meminfo_path: str = "/proc/meminfo",
    nvidia_smi_query: Optional[
        Callable[[], Tuple[Tuple[str, ...], Tuple[Optional[int], ...], Tuple[Optional[int], ...]]]
    ] = None,
) -> HardwareInfo:
    """Inspect local CPU count, available RAM, visible GPUs, and GPU VRAM."""
    cpu_count = max(1, os.cpu_count() or 1)
    gpu_names, gpu_totals, gpu_frees = (
        nvidia_smi_query()
        if nvidia_smi_query is not None
        else (() , (), ()) if gpu_detector is not None else _query_nvidia_smi()
    )
    if gpu_detector is not None:
        gpus = tuple(gpu_detector())
    else:
        tf_gpus = _detect_tf_gpus()
        gpus = tf_gpus if tf_gpus else tuple(f"/GPU:{i}" for i in range(len(gpu_names)))
    total_ram, avail_ram = _read_linux_meminfo(meminfo_path)
    return HardwareInfo(
        cpu_count=cpu_count,
        gpus=gpus,
        total_ram_bytes=total_ram,
        available_ram_bytes=avail_ram,
        gpu_memory_total_bytes=gpu_totals,
        gpu_memory_free_bytes=gpu_frees,
        gpu_names=gpu_names,
    )


def validate_compute_config(config: ComputeConfig) -> None:
    """Validate a ``ComputeConfig`` instance, raising ``ValueError`` on bad settings."""
    if config.mode not in VALID_DEVICE_MODES:
        raise ValueError(
            f"Unsupported device mode {config.mode!r}; expected one of {VALID_DEVICE_MODES}."
        )
    if config.num_gpus is not None and config.num_gpus < 0:
        raise ValueError(f"num_gpus must be >= 0 (got {config.num_gpus}).")
    if config.num_cpus is not None and config.num_cpus <= 0:
        raise ValueError(f"num_cpus must be >= 1 (got {config.num_cpus}).")
    if config.cpu_threads is not None and config.cpu_threads <= 0:
        raise ValueError(f"cpu_threads must be >= 1 (got {config.cpu_threads}).")
    if config.inter_op_threads is not None and config.inter_op_threads <= 0:
        raise ValueError(f"inter_op_threads must be >= 1 (got {config.inter_op_threads}).")
    if not math.isfinite(config.gpu_weight) or config.gpu_weight <= 0:
        raise ValueError(f"gpu_weight must be finite and > 0 (got {config.gpu_weight}).")
    if not math.isfinite(config.cpu_weight) or config.cpu_weight <= 0:
        raise ValueError(f"cpu_weight must be finite and > 0 (got {config.cpu_weight}).")
    if config.gpu_memory_fraction is not None and (
        not math.isfinite(config.gpu_memory_fraction)
        or not (0.0 < config.gpu_memory_fraction <= 1.0)
    ):
        raise ValueError(
            f"gpu_memory_fraction must be in (0, 1] (got {config.gpu_memory_fraction})."
        )


def _default_multi_cpu_count(cpu_count: int) -> int:
    """Choose a balanced logical CPU tower count without severe oversubscription."""
    if cpu_count <= 2:
        return max(1, cpu_count)
    return min(max(2, cpu_count // 2), 8)


def resolve_devices(
    config: ComputeConfig, hardware: Optional[HardwareInfo] = None
) -> DevicePlan:
    """Create a concrete ``DevicePlan`` from user configuration and local hardware."""
    validate_compute_config(config)
    hw = hardware if hardware is not None else detect_hardware()

    avail_gpus = len(hw.gpus)
    requested_gpus = avail_gpus if config.num_gpus is None else min(config.num_gpus, avail_gpus)

    if config.mode == "gpu":
        if avail_gpus == 0:
            raise RuntimeError("Device mode 'gpu' requested, but no GPUs were detected.")
        if requested_gpus == 0:
            raise RuntimeError("Device mode 'gpu' requested with --num-gpus 0.")
        devices = (DeviceSpec("/GPU:0", "GPU", config.gpu_weight),)
        tf_gpu_count: Optional[int] = 1
        tf_cpu_count: Optional[int] = 1
        ps_device = "/GPU:0"

    elif config.mode == "multi-gpu":
        if requested_gpus == 0:
            raise RuntimeError(
                "Device mode 'multi-gpu' requested, but no usable GPUs were found."
            )
        devices = tuple(
            DeviceSpec(f"/GPU:{i}", "GPU", config.gpu_weight)
            for i in range(requested_gpus)
        )
        tf_gpu_count = requested_gpus
        tf_cpu_count = 1
        # Keep parameters & Adam slots in fast GPU VRAM instead of bouncing over PCIe via CPU.
        ps_device = "/GPU:0"

    elif config.mode == "cpu":
        devices = (DeviceSpec("/CPU:0", "CPU", config.cpu_weight),)
        tf_gpu_count = 0
        tf_cpu_count = 1
        ps_device = "/CPU:0"

    elif config.mode == "multi-cpu":
        n_cpu = (
            config.num_cpus
            if config.num_cpus is not None
            else _default_multi_cpu_count(hw.cpu_count)
        )
        devices = tuple(
            DeviceSpec(f"/CPU:{i}", "CPU", config.cpu_weight) for i in range(n_cpu)
        )
        tf_gpu_count = 0
        tf_cpu_count = n_cpu
        ps_device = "/CPU:0"

    elif config.mode == "all":
        dev_list: List[DeviceSpec] = [
            DeviceSpec(f"/GPU:{i}", "GPU", config.gpu_weight)
            for i in range(requested_gpus)
        ]
        n_cpu = config.num_cpus if config.num_cpus is not None else 1
        for i in range(n_cpu):
            dev_list.append(DeviceSpec(f"/CPU:{i}", "CPU", config.cpu_weight))
        devices = tuple(dev_list)
        tf_gpu_count = requested_gpus
        tf_cpu_count = n_cpu
        # Keep parameters on /GPU:0 when any GPU exists so GPU steps never stall on PCIe Adam updates.
        ps_device = "/GPU:0" if requested_gpus > 0 else "/CPU:0"

    else:  # "auto"
        if requested_gpus > 0:
            devices = tuple(
                DeviceSpec(f"/GPU:{i}", "GPU", config.gpu_weight)
                for i in range(requested_gpus)
            )
            tf_gpu_count = requested_gpus
            tf_cpu_count = 1
            ps_device = "/GPU:0"
        else:
            devices = (DeviceSpec("/CPU:0", "CPU", config.cpu_weight),)
            tf_gpu_count = 0
            tf_cpu_count = 1
            ps_device = "/CPU:0"

    cpu_towers = max(1, sum(1 for d in devices if d.kind == "CPU"))
    if config.cpu_threads is not None:
        intra_threads = config.cpu_threads
    else:
        intra_threads = max(1, hw.cpu_count // cpu_towers)

    if config.inter_op_threads is not None:
        inter_threads = config.inter_op_threads
    else:
        inter_threads = max(1, min(4, hw.cpu_count))

    return DevicePlan(
        mode=config.mode,
        devices=devices,
        ps_device=ps_device,
        tf_cpu_device_count=tf_cpu_count,
        tf_gpu_device_count=tf_gpu_count,
        intra_op_threads=intra_threads,
        inter_op_threads=inter_threads,
    )


def split_batch_even(total_size: int, num_devices: int) -> List[int]:
    """Split ``total_size`` as evenly as possible across ``num_devices``."""
    if total_size < 0:
        raise ValueError(f"total_size must be >= 0 (got {total_size}).")
    if num_devices <= 0:
        raise ValueError(f"num_devices must be >= 1 (got {num_devices}).")
    base, rem = divmod(total_size, num_devices)
    return [base + (1 if i < rem else 0) for i in range(num_devices)]


def split_batch_weighted(total_size: int, weights: Sequence[float]) -> List[int]:
    """Split ``total_size`` proportionally to positive ``weights`` with exact sum.

    Uses the largest-remainder method. When ``total_size >= len(weights)``, every
    device is guaranteed at least 1 item so no device is needlessly starved.
    """
    if total_size < 0:
        raise ValueError(f"total_size must be >= 0 (got {total_size}).")
    if not weights:
        raise ValueError("weights must be non-empty.")
    clean_weights = [float(w) for w in weights]
    if any(not math.isfinite(w) or w <= 0.0 for w in clean_weights):
        raise ValueError(f"All weights must be finite and > 0 (got {weights!r}).")

    n = len(clean_weights)
    if total_size == 0:
        return [0] * n
    if n == 1:
        return [total_size]

    weight_sum = sum(clean_weights)
    quotas = [(w / weight_sum) * total_size for w in clean_weights]
    alloc = [int(math.floor(q)) for q in quotas]
    remainders = [q - a for q, a in zip(quotas, alloc)]
    leftover = total_size - sum(alloc)

    for idx in sorted(range(n), key=lambda i: (-remainders[i], i))[:leftover]:
        alloc[idx] += 1

    # Ensure every device gets at least 1 item if there are enough items to go around.
    if total_size >= n:
        for i in range(n):
            if alloc[i] == 0:
                donor = max(range(n), key=lambda j: alloc[j])
                alloc[donor] -= 1
                alloc[i] += 1

    return alloc


def estimate_batch_memory_bytes(
    batch_size: int,
    seq_length: int,
    layer_dim: int,
    vocab_size: int,
    training: bool = True,
) -> int:
    """Rough estimate of activation/tensor working memory per batch (bytes)."""
    # 5 ResBlocks with 2 convs each for G (and D + interpolates during training).
    elems_per_sample = seq_length * (layer_dim * 24 + vocab_size * 4)
    multiplier = 6 if training else 1
    return max(0, int(batch_size) * elems_per_sample * 4 * multiplier)


def check_memory_budget(
    batch_size: int,
    seq_length: int,
    layer_dim: int,
    vocab_size: int,
    hardware: Optional[HardwareInfo] = None,
    training: bool = True,
    warn_fraction: float = 0.8,
) -> Tuple[int, Optional[int], bool]:
    """Check estimated batch memory against available system RAM.

    Returns:
        ``(estimated_bytes, available_ram_bytes, within_budget)``.
    """
    est = estimate_batch_memory_bytes(batch_size, seq_length, layer_dim, vocab_size, training)
    hw = hardware if hardware is not None else detect_hardware()
    avail = hw.available_ram_bytes
    if avail is None:
        return est, None, True
    ok = est <= int(avail * warn_fraction)
    if not ok:
        msg = (
            f"Estimated batch memory ({est / (1024 ** 2):.1f} MiB) exceeds "
            f"{warn_fraction:.0%} of available RAM ({avail / (1024 ** 2):.1f} MiB). "
            "Consider reducing --batch-size."
        )
        console.warn(msg, component="compute")
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return est, avail, ok


def _largest_power_of_two_at_most(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value.bit_length() - 1)


def auto_select_batch_size(
    plan: DevicePlan,
    hardware: HardwareInfo,
    seq_length: int,
    layer_dim: int,
    vocab_size: int,
    training: bool = True,
    gpu_memory_fraction: Optional[float] = None,
    ram_fraction: float = 0.5,
    min_batch: Optional[int] = None,
    max_batch: Optional[int] = None,
    max_dataset_rows: Optional[int] = None,
) -> int:
    """Choose the largest safe power-of-two batch size for the active ``DevicePlan``.

    Respects per-GPU free/total VRAM (when reported by ``nvidia-smi``) and available
    system RAM, leaving headroom for cuDNN workspaces, optimizer state, and OS cache.
    """
    bytes_per_sample = max(
        1, estimate_batch_memory_bytes(1, seq_length, layer_dim, vocab_size, training=training)
    )
    default_min = 64
    default_max = 512 if training else 16384
    lo = max(1, min_batch if min_batch is not None else default_min)
    hi = max(lo, max_batch if max_batch is not None else default_max)
    if max_dataset_rows is not None and max_dataset_rows > 0:
        hi = min(hi, max_dataset_rows)
        lo = min(lo, hi)

    weights = plan.weights
    total_weight = sum(weights)
    workspace_reserve = (512 if training else 256) * 1024 * 1024
    # Account for CPU-side host buffers and OS cache when computing RAM limits.
    ram_budget_total = (
        int(hardware.available_ram_bytes * ram_fraction)
        if hardware.available_ram_bytes is not None
        else None
    )

    total_cap = hi
    reason_parts: List[str] = []

    gpu_idx = 0
    for dev, weight in zip(plan.devices, weights):
        share = weight / total_weight
        if dev.kind == "GPU":
            free_b = (
                hardware.gpu_memory_free_bytes[gpu_idx]
                if gpu_idx < len(hardware.gpu_memory_free_bytes)
                else None
            )
            total_b = (
                hardware.gpu_memory_total_bytes[gpu_idx]
                if gpu_idx < len(hardware.gpu_memory_total_bytes)
                else None
            )
            gpu_idx += 1

            usable_vram: Optional[int] = None
            if gpu_memory_fraction is not None and total_b is not None:
                capped = int(total_b * gpu_memory_fraction * 0.85)
                usable_vram = min(capped, int(free_b * 0.85)) if free_b is not None else capped
            elif free_b is not None:
                usable_vram = int(free_b * 0.75)
            elif total_b is not None:
                usable_vram = int(total_b * 0.70)

            if usable_vram is not None:
                net_vram = max(bytes_per_sample, usable_vram - workspace_reserve)
                dev_max_samples = max(1, net_vram // bytes_per_sample)
                # Convert per-device sample limit back to total batch size via its weight share.
                implied_total = max(1, int(dev_max_samples / max(1e-6, share)))
                total_cap = min(total_cap, implied_total)
                reason_parts.append(
                    f"{dev.name}({net_vram / (1024 ** 2):.0f} MiB usable)"
                )
        else:
            if ram_budget_total is not None:
                cpu_budget = max(bytes_per_sample, int(ram_budget_total * share))
                dev_max_samples = max(1, cpu_budget // bytes_per_sample)
                implied_total = max(1, int(dev_max_samples / max(1e-6, share)))
                total_cap = min(total_cap, implied_total)
                reason_parts.append(
                    f"{dev.name}({cpu_budget / (1024 ** 2):.0f} MiB RAM)"
                )

    if not reason_parts:
        # Unknown VRAM and RAM: choose a safe power-of-two default scaled by device count.
        chosen = min(hi, max(lo, _largest_power_of_two_at_most(default_min * len(plan.devices))))
        console.info(
            f"Auto batch size: {chosen} (no VRAM/RAM limit reported; using safe baseline)",
            component="compute",
        )
        return chosen

    clamped = max(lo, min(hi, total_cap))
    chosen = _largest_power_of_two_at_most(clamped)
    if chosen < lo:
        chosen = lo
    if max_dataset_rows is not None and chosen > max_dataset_rows:
        chosen = max(1, max_dataset_rows)

    console.ok(
        f"Auto batch size: {chosen} (limits: {', '.join(reason_parts)}; "
        f"~{estimate_batch_memory_bytes(chosen, seq_length, layer_dim, vocab_size, training) / (1024 ** 2):.1f} MiB est.)",
        component="compute",
    )
    return chosen


def make_device_setter(tower_device: str, ps_device: str) -> Callable[[Any], str]:
    """Return a TF1-compatible device placement function placing variables on ``ps_device``."""

    def _assign(op: Any) -> str:
        op_type = getattr(op, "type", "")
        if op_type in _VAR_OP_TYPES:
            return ps_device
        return tower_device

    return _assign


def configure_tf32(enable: bool = True) -> bool:
    """Toggle TensorFloat-32 execution for FP32 matmul/conv on Ampere+ GPUs.

    Keeps all model variables and checkpoints in pure ``float32``. Returns True
    if the active TensorFlow runtime accepted the setting, else False.
    """
    try:
        import tensorflow as tf
    except Exception:
        return False

    targets = [
        getattr(getattr(tf, "config", None), "experimental", None),
        getattr(
            getattr(getattr(getattr(tf, "compat", None), "v1", None), "config", None),
            "experimental",
            None,
        ),
    ]
    for exp in targets:
        fn = getattr(exp, "enable_tensor_float_32_execution", None)
        if callable(fn):
            try:
                fn(bool(enable))
                console.info(
                    f"TensorFloat-32 (TF32) execution {'enabled' if enable else 'disabled'} "
                    "(checkpoints remain FP32).",
                    component="compute",
                )
                return True
            except Exception:
                return False
    return False


def build_session_config(plan: DevicePlan, config: ComputeConfig):
    """Build a ``tf.compat.v1.ConfigProto`` tuned for ``plan`` and ``config``."""
    import tensorflow.compat.v1 as tf

    device_count = {}
    if plan.tf_cpu_device_count is not None:
        device_count["CPU"] = plan.tf_cpu_device_count
    if plan.tf_gpu_device_count is not None:
        device_count["GPU"] = plan.tf_gpu_device_count

    gpu_options = tf.GPUOptions(allow_growth=config.gpu_memory_growth)
    if plan.num_gpus > 0:
        # Allow TensorFlow to treat host-pinned buffers as GPU-compatible for faster H2D DMA.
        gpu_options.force_gpu_compatible = True
    if config.gpu_memory_fraction is not None:
        gpu_options.per_process_gpu_memory_fraction = config.gpu_memory_fraction

    cfg_proto = tf.ConfigProto(
        allow_soft_placement=True,
        log_device_placement=False,
        device_count=device_count or None,
        gpu_options=gpu_options,
        intra_op_parallelism_threads=plan.intra_op_threads,
        inter_op_parallelism_threads=plan.inter_op_threads,
    )
    if config.xla_jit:
        console.info("Enabling XLA JIT compilation (global_jit_level=ON_1).", component="compute")
        cfg_proto.graph_options.optimizer_options.global_jit_level = (
            tf.OptimizerOptions.ON_1
        )
    return cfg_proto


def _is_packable_dense_tensor(tensor: Any, tf_mod: Any) -> bool:
    """Return True if ``tensor`` is a dense floating tensor with a fully static shape."""
    if tensor is None:
        return False
    # Reject IndexedSlices or sparse tensors (they lack a dense static shape).
    if hasattr(tensor, "indices") and hasattr(tensor, "values"):
        return False
    shape = getattr(tensor, "shape", None)
    if shape is None:
        return False
    is_fully_defined = getattr(shape, "is_fully_defined", None)
    if callable(is_fully_defined) and not is_fully_defined():
        return False
    dtype = getattr(tensor, "dtype", None)
    is_floating = getattr(dtype, "is_floating", None)
    if is_floating is None:
        return dtype in (getattr(tf_mod, "float32", None), getattr(tf_mod, "float64", None))
    return bool(is_floating)


def _tensor_num_elements(tensor: Any) -> int:
    dims = tensor.shape.as_list() if hasattr(tensor.shape, "as_list") else list(tensor.shape)
    total = 1
    for d in dims:
        total *= int(d)
    return total


def average_gradients(
    tower_grads: Sequence[Sequence[Tuple[Any, Any]]],
    tower_weights: Optional[Sequence[float]] = None,
    reduce_device: str = "/CPU:0",
    pack_tensors: bool = True,
    tower_devices: Optional[Sequence[str]] = None,
) -> List[Tuple[Any, Any]]:
    """Compute weighted average of gradients across towers without losing None grads.

    When ``pack_tensors=True`` and multiple dense same-dtype gradients exist, each
    tower flattens them into one contiguous 1D buffer before cross-device reduction.
    On small models like PassGAN this turns dozens of tiny PCIe transfers and
    ``tf.add_n`` launches into a single fused transfer and single reduction kernel.
    """
    if not tower_grads:
        raise ValueError("tower_grads must be non-empty.")
    if len(tower_grads) == 1:
        return list(tower_grads[0])

    import tensorflow.compat.v1 as tf

    num_towers = len(tower_grads)
    if tower_weights is None:
        raw_weights = [1.0] * num_towers
    else:
        if len(tower_weights) != num_towers:
            raise ValueError("tower_weights length must match tower_grads length.")
        raw_weights = [float(w) for w in tower_weights]

    if tower_devices is not None and len(tower_devices) != num_towers:
        raise ValueError("tower_devices length must match tower_grads length.")

    total_w = sum(raw_weights)
    if total_w <= 0:
        raise ValueError("Sum of tower_weights must be positive.")
    norm_weights = [w / total_w for w in raw_weights]
    equal_weights = all(abs(w - norm_weights[0]) <= 1e-9 for w in norm_weights)

    entries = list(zip(*tower_grads))
    result: List[Optional[Tuple[Any, Any]]] = [None] * len(entries)

    # Identify dense tensors sharing the same dtype across every tower for fused packing.
    pack_groups: dict[Any, List[int]] = {}
    if pack_tensors:
        for idx, grad_and_vars in enumerate(entries):
            grads = [g for g, _v in grad_and_vars]
            if all(_is_packable_dense_tensor(g, tf) for g in grads):
                dtypes = {g.dtype for g in grads}
                if len(dtypes) == 1:
                    dt = next(iter(dtypes))
                    pack_groups.setdefault(dt, []).append(idx)

    packed_indices: set[int] = set()
    for dt, group_indices in pack_groups.items():
        if len(group_indices) < 2:
            continue
        packed_indices.update(group_indices)
        orig_shapes = [
            entries[idx][0][0].shape.as_list()
            if hasattr(entries[idx][0][0].shape, "as_list")
            else list(entries[idx][0][0].shape)
            for idx in group_indices
        ]
        sizes = [_tensor_num_elements(entries[idx][0][0]) for idx in group_indices]

        # Flatten locally on each tower so only ONE contiguous buffer crosses PCIe per tower.
        flat_per_tower = []
        for t_idx in range(num_towers):
            tower_dev = tower_devices[t_idx] if tower_devices is not None else None
            ctx = tf.device(tower_dev) if tower_dev is not None else _nullcontext()
            with ctx:
                flat_parts = [
                    tf.reshape(entries[idx][t_idx][0], [-1]) for idx in group_indices
                ]
                flat_per_tower.append(tf.concat(flat_parts, axis=0))

        with tf.device(reduce_device):
            if equal_weights:
                summed = tf.add_n(flat_per_tower)
                reduced = summed * tf.cast(norm_weights[0], dt)
            else:
                weighted_flats = [
                    tf.cast(w, dt) * flat for flat, w in zip(flat_per_tower, norm_weights)
                ]
                reduced = tf.add_n(weighted_flats)

            unpacked = tf.split(reduced, sizes, axis=0)
            for idx, flat_grad, shape in zip(group_indices, unpacked, orig_shapes):
                var = entries[idx][0][1]
                result[idx] = (tf.reshape(flat_grad, shape), var)

    # Fallback element-by-element reduction for unpacked entries (None, sparse, or singletons).
    with tf.device(reduce_device):
        for idx, grad_and_vars in enumerate(entries):
            if idx in packed_indices:
                continue
            var = grad_and_vars[0][1]
            present = [
                (grad, w)
                for (grad, _v), w in zip(grad_and_vars, norm_weights)
                if grad is not None
            ]
            if not present:
                result[idx] = (None, var)
            elif len(present) == 1:
                grad, w = present[0]
                result[idx] = (_scale_gradient(grad, w, tf), var)
            elif equal_weights and len(present) == num_towers and all(
                not (hasattr(g, "indices") and hasattr(g, "values")) for g, _w in present
            ):
                summed = tf.add_n([g for g, _w in present])
                result[idx] = (summed * tf.cast(norm_weights[0], summed.dtype), var)
            else:
                weighted_terms = [
                    _scale_gradient(grad, w, tf) for grad, w in present
                ]
                result[idx] = (tf.add_n(weighted_terms), var)

    return [item for item in result if item is not None]


def _scale_gradient(grad: Any, weight: float, tf_mod: Any) -> Any:
    """Scale a dense Tensor or IndexedSlices gradient by a scalar weight."""
    if hasattr(grad, "indices") and hasattr(grad, "values"):
        scaled_values = tf_mod.cast(weight, grad.values.dtype) * grad.values
        indexed_cls = getattr(tf_mod, "IndexedSlices", None)
        if indexed_cls is not None:
            return indexed_cls(scaled_values, grad.indices, getattr(grad, "dense_shape", None))
        return grad
    return tf_mod.cast(weight, grad.dtype) * grad


class _nullcontext:
    """Minimal no-op context manager for optional tf.device scopes."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: Any) -> bool:
        return False


def build_multi_device_sample_graph(
    batch_size: int,
    seq_length: int,
    layer_dim: int,
    vocab_size: int,
    plan: DevicePlan,
    fast_gpu_conv: bool = True,
):
    """Build a single- or multi-device sampling graph sharing Generator weights.

    Variables are kept on ``plan.ps_device`` with exact original names so all
    pretrained checkpoints restore without modification.
    """
    import tensorflow.compat.v1 as tf

    active_alloc = [
        (dev, count)
        for dev, count in zip(plan.devices, split_batch_weighted(batch_size, plan.weights))
        if count > 0
    ]
    alloc_str = ", ".join(f"{d.name}={c}" for d, c in active_alloc)
    console.info(
        f"Building sampling graph across {len(active_alloc)} tower(s): {alloc_str} (ps={plan.ps_device})",
        component="compute",
    )

    tower_outputs = []
    for dev, sub_batch in active_alloc:
        fmt = "NCW" if (fast_gpu_conv and dev.kind == "GPU") else "NWC"
        setter = make_device_setter(dev.name, plan.ps_device)
        with tf.device(setter), conv1d.use_data_format(fmt):
            fake_part = models.Generator(sub_batch, seq_length, layer_dim, vocab_size)
            tower_outputs.append(fake_part)

    if len(tower_outputs) == 1:
        return tower_outputs[0]

    with tf.device(plan.ps_device):
        return tf.concat(tower_outputs, axis=0)


def build_multi_device_train_graph(
    batch_size: int,
    seq_length: int,
    layer_dim: int,
    vocab_size: int,
    lamb: float,
    learning_rate: float,
    plan: DevicePlan,
    fast_gpu_conv: bool = True,
    real_inputs_tensor=None,
    tower_real_inputs_tensors: Optional[Sequence[Any]] = None,
    pack_gradients: bool = True,
):
    """Build a single- or multi-device WGAN-GP training graph preserving model names.

    Returns a dictionary with ``real_inputs_discrete``, ``fake_inputs``, ``disc_cost``,
    ``gen_cost``, ``gen_train_op``, ``disc_train_op``, ``gen_params``, ``disc_params``,
    ``gen_grads_and_vars``, ``disc_grads_and_vars``, and ``tower_sizes``.
    """
    import tensorflow.compat.v1 as tf

    active_alloc = [
        (dev, count)
        for dev, count in zip(plan.devices, split_batch_weighted(batch_size, plan.weights))
        if count > 0
    ]
    tower_sizes = [count for _dev, count in active_alloc]
    tower_devices = [dev.name for dev, _count in active_alloc]
    alloc_str = ", ".join(f"{d.name}={c}" for d, c in active_alloc)
    console.info(
        f"Building WGAN-GP training graph across {len(active_alloc)} tower(s): "
        f"{alloc_str} (ps={plan.ps_device})",
        component="compute",
    )

    if tower_real_inputs_tensors is not None:
        if len(tower_real_inputs_tensors) != len(active_alloc):
            raise ValueError(
                f"tower_real_inputs_tensors length ({len(tower_real_inputs_tensors)}) "
                f"must match active tower count ({len(active_alloc)})."
            )
        real_inputs_discrete = tower_real_inputs_tensors[0]
        real_splits = list(tower_real_inputs_tensors)
    else:
        if real_inputs_tensor is not None:
            real_inputs_discrete = real_inputs_tensor
        else:
            real_inputs_discrete = tf.placeholder(
                tf.int32, shape=[batch_size, seq_length], name="real_inputs_discrete"
            )
        if len(active_alloc) == 1:
            real_splits = [real_inputs_discrete]
        else:
            with tf.device(plan.ps_device):
                real_splits = tf.split(real_inputs_discrete, tower_sizes, axis=0)
    gen_opt = tf.train.AdamOptimizer(
        learning_rate=learning_rate, beta1=0.5, beta2=0.9
    )
    disc_opt = tf.train.AdamOptimizer(
        learning_rate=learning_rate, beta1=0.5, beta2=0.9
    )

    tower_gen_grads = []
    tower_disc_grads = []
    tower_disc_costs = []
    tower_gen_costs = []
    tower_fakes = []
    gen_params = None
    disc_params = None

    for (dev, sub_batch), real_part_discrete in zip(active_alloc, real_splits):
        # Use native NCW on GPU towers to eliminate 2 transposes per Conv1D layer.
        fmt = "NCW" if (fast_gpu_conv and dev.kind == "GPU") else "NWC"
        setter = make_device_setter(dev.name, plan.ps_device)
        with tf.device(setter), conv1d.use_data_format(fmt):
            real_inputs = tf.one_hot(real_part_discrete, vocab_size)
            fake_inputs = models.Generator(
                sub_batch, seq_length, layer_dim, vocab_size
            )
            disc_real = models.Discriminator(
                real_inputs, seq_length, layer_dim, vocab_size
            )
            disc_fake = models.Discriminator(
                fake_inputs, seq_length, layer_dim, vocab_size
            )

            disc_cost_part = tf.reduce_mean(disc_fake) - tf.reduce_mean(disc_real)
            gen_cost_part = -tf.reduce_mean(disc_fake)

            # WGAN-GP Lipschitz penalty with epsilon inside sqrt to prevent NaN gradients.
            alpha = tf.random.uniform(
                shape=[sub_batch, 1, 1], minval=0.0, maxval=1.0
            )
            differences = fake_inputs - real_inputs
            interpolates = real_inputs + (alpha * differences)
            disc_interpolates = models.Discriminator(
                interpolates, seq_length, layer_dim, vocab_size
            )
            gradients = tf.gradients(
                disc_interpolates, [interpolates], colocate_gradients_with_ops=True
            )[0]
            slopes = tf.sqrt(tf.reduce_sum(tf.square(gradients), axis=[1, 2]) + 1e-12)
            gradient_penalty = tf.reduce_mean((slopes - 1.0) ** 2)
            disc_cost_part += lamb * gradient_penalty

            if gen_params is None:
                gen_params = lib.params_with_name("Generator")
                disc_params = lib.params_with_name("Discriminator")

            # Colocate backward ops with forward ops to avoid cross-GPU PCIe ping-pong.
            gen_gvs = gen_opt.compute_gradients(
                gen_cost_part, var_list=gen_params, colocate_gradients_with_ops=True
            )
            disc_gvs = disc_opt.compute_gradients(
                disc_cost_part, var_list=disc_params, colocate_gradients_with_ops=True
            )

            tower_gen_grads.append(gen_gvs)
            tower_disc_grads.append(disc_gvs)
            tower_disc_costs.append(disc_cost_part)
            tower_gen_costs.append(gen_cost_part)
            tower_fakes.append(fake_inputs)

    total_items = float(sum(tower_sizes))
    weights = [s / total_items for s in tower_sizes]

    with tf.device(plan.ps_device):
        gen_gvs_avg = average_gradients(
            tower_gen_grads,
            weights,
            plan.ps_device,
            pack_tensors=pack_gradients,
            tower_devices=tower_devices,
        )
        disc_gvs_avg = average_gradients(
            tower_disc_grads,
            weights,
            plan.ps_device,
            pack_tensors=pack_gradients,
            tower_devices=tower_devices,
        )
        disc_cost = (
            tower_disc_costs[0]
            if len(tower_disc_costs) == 1
            else tf.add_n([w * c for w, c in zip(weights, tower_disc_costs)])
        )
        gen_cost = (
            tower_gen_costs[0]
            if len(tower_gen_costs) == 1
            else tf.add_n([w * c for w, c in zip(weights, tower_gen_costs)])
        )
        fake_all = (
            tower_fakes[0] if len(tower_fakes) == 1 else tf.concat(tower_fakes, axis=0)
        )
        gen_train_op = gen_opt.apply_gradients(gen_gvs_avg)
        disc_train_op = disc_opt.apply_gradients(disc_gvs_avg)

    return {
        "real_inputs_discrete": real_inputs_discrete,
        "fake_inputs": fake_all,
        "disc_cost": disc_cost,
        "gen_cost": gen_cost,
        "gen_train_op": gen_train_op,
        "disc_train_op": disc_train_op,
        "gen_params": gen_params,
        "disc_params": disc_params,
        "gen_grads_and_vars": gen_gvs_avg,
        "disc_grads_and_vars": disc_gvs_avg,
        "gen_optimizer": gen_opt,
        "disc_optimizer": disc_opt,
        "tower_sizes": tower_sizes,
    }


def add_compute_args(parser: argparse.ArgumentParser) -> None:
    """Register shared hardware placement, threading, and memory flags on ``parser``."""
    group = parser.add_argument_group("compute & hardware")
    group.add_argument(
        "--device",
        choices=VALID_DEVICE_MODES,
        default="auto",
        help="Execution mode: auto, cpu, gpu, multi-cpu, multi-gpu, or all (CPU+GPU).",
    )
    group.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        dest="num_gpus",
        help="Maximum number of GPUs to use (default: all detected).",
    )
    group.add_argument(
        "--num-cpus",
        type=int,
        default=None,
        dest="num_cpus",
        help="Number of logical CPU towers for multi-cpu or all mode.",
    )
    group.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        dest="cpu_threads",
        help="Intra-op CPU threads per CPU tower (default: auto).",
    )
    group.add_argument(
        "--inter-op-threads",
        type=int,
        default=None,
        dest="inter_op_threads",
        help="Inter-op CPU thread pool size (default: auto).",
    )
    group.add_argument(
        "--gpu-weight",
        type=float,
        default=1.0,
        dest="gpu_weight",
        help="Relative batch weight per GPU in multi-device/all mode (default: 1.0).",
    )
    group.add_argument(
        "--cpu-weight",
        type=float,
        default=0.25,
        dest="cpu_weight",
        help="Relative batch weight per CPU tower in all mode (default: 0.25).",
    )
    group.add_argument(
        "--no-gpu-memory-growth",
        action="store_true",
        dest="no_gpu_memory_growth",
        help="Disable dynamic GPU memory growth (pre-allocate all VRAM).",
    )
    group.add_argument(
        "--gpu-memory-fraction",
        type=float,
        default=None,
        dest="gpu_memory_fraction",
        help="Optional fraction (0, 1] of GPU memory allowed per process.",
    )
    group.add_argument(
        "--no-fast-conv",
        action="store_true",
        dest="no_fast_conv",
        help="Disable native NCW Conv1D layout on GPU towers (use NWC transpose fallback).",
    )
    group.add_argument(
        "--xla",
        action="store_true",
        dest="xla",
        help="Enable TensorFlow XLA JIT compilation (can accelerate small Conv1D models on GPU).",
    )
    group.add_argument(
        "--no-tf32",
        action="store_true",
        dest="no_tf32",
        help="Disable TensorFloat-32 (TF32) execution on Ampere+ GPUs (use strict FP32).",
    )
    group.add_argument(
        "--no-grad-packing",
        action="store_true",
        dest="no_grad_packing",
        help="Disable fused flat-buffer gradient packing during multi-device reduction.",
    )


def compute_config_from_args(args: argparse.Namespace) -> ComputeConfig:
    """Build and validate a ``ComputeConfig`` from parsed CLI arguments."""
    cfg = ComputeConfig(
        mode=getattr(args, "device", "auto"),
        num_gpus=getattr(args, "num_gpus", None),
        num_cpus=getattr(args, "num_cpus", None),
        cpu_threads=getattr(args, "cpu_threads", None),
        inter_op_threads=getattr(args, "inter_op_threads", None),
        gpu_weight=getattr(args, "gpu_weight", 1.0),
        cpu_weight=getattr(args, "cpu_weight", 0.25),
        gpu_memory_growth=not getattr(args, "no_gpu_memory_growth", False),
        gpu_memory_fraction=getattr(args, "gpu_memory_fraction", None),
        fast_gpu_conv=not getattr(args, "no_fast_conv", False),
        xla_jit=bool(getattr(args, "xla", False)),
        tf32=not bool(getattr(args, "no_tf32", False)),
        pack_gradients=not bool(getattr(args, "no_grad_packing", False)),
    )
    validate_compute_config(cfg)
    return cfg
