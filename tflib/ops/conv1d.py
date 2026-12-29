"""1D convolution layer compatible with modern TensorFlow and legacy checkpoints."""

from __future__ import annotations

import contextlib
from typing import Iterator, Optional, Tuple

import numpy as np

import tflib as lib

_default_weightnorm = False
_WEIGHTNORM_EPS = 1e-12
_VALID_FORMATS = ("NWC", "NCW")
_data_format = "NWC"


def set_data_format(fmt: str) -> None:
    """Set Conv1D compute layout: ``'NWC'`` (CPU-safe) or ``'NCW'`` (fast native GPU)."""
    global _data_format
    if fmt not in _VALID_FORMATS:
        raise ValueError(f"Unsupported Conv1D data_format {fmt!r}; expected one of {_VALID_FORMATS}.")
    _data_format = fmt


def get_data_format() -> str:
    """Return the active Conv1D compute layout."""
    return _data_format


@contextlib.contextmanager
def use_data_format(fmt: str) -> Iterator[None]:
    """Temporarily override Conv1D compute layout (e.g. ``'NCW'`` on GPU towers)."""
    prev = _data_format
    set_data_format(fmt)
    try:
        yield
    finally:
        set_data_format(prev)


def enable_default_weightnorm() -> None:
    """Enable weight normalization by default for Conv1D layers."""
    global _default_weightnorm
    _default_weightnorm = True


def disable_default_weightnorm() -> None:
    """Disable weight normalization by default for Conv1D layers."""
    global _default_weightnorm
    _default_weightnorm = False


def _validate_conv1d_args(
    name: str,
    input_dim: int,
    output_dim: int,
    filter_size: int,
    stride: int,
    mask_type: Optional[Tuple[str, int]],
) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string.")
    if input_dim <= 0 or output_dim <= 0:
        raise ValueError(
            f"input_dim and output_dim must be positive (got {input_dim}, {output_dim})."
        )
    if filter_size <= 0:
        raise ValueError(f"filter_size must be positive (got {filter_size}).")
    if stride <= 0:
        raise ValueError(f"stride must be positive (got {stride}).")
    if mask_type is not None:
        if not isinstance(mask_type, (tuple, list)) or len(mask_type) != 2:
            raise ValueError("mask_type must be a (mode, n_channels) 2-tuple or None.")
        mode, mask_n_channels = mask_type
        if mode not in ("a", "b"):
            raise ValueError(f"mask_type mode must be 'a' or 'b' (got {mode!r}).")
        if not isinstance(mask_n_channels, int) or mask_n_channels <= 0:
            raise ValueError(
                f"mask_n_channels must be a positive int (got {mask_n_channels!r})."
            )


def _build_mask(
    filter_size: int,
    input_dim: int,
    output_dim: int,
    mask_type: str,
    mask_n_channels: int,
) -> np.ndarray:
    mask = np.ones((filter_size, input_dim, output_dim), dtype=np.float32)
    center = filter_size // 2

    # Mask out future locations; filter shape is (width, input_channels, output_channels).
    mask[center + 1 :, :, :] = 0.0

    # Mask out future channels.
    for i in range(mask_n_channels):
        for j in range(mask_n_channels):
            if (mask_type == "a" and i >= j) or (mask_type == "b" and i > j):
                mask[center, i::mask_n_channels, j::mask_n_channels] = 0.0
    return mask


def Conv1D(
    name: str,
    input_dim: int,
    output_dim: int,
    filter_size: int,
    inputs,
    he_init: bool = True,
    mask_type: Optional[Tuple[str, int]] = None,
    stride: int = 1,
    weightnorm: Optional[bool] = None,
    biases: bool = True,
    gain: float = 1.0,
):
    """Apply a 1D convolution over channels-first input tensors.

    Args:
        name: Variable name prefix (preserved for checkpoint compatibility).
        input_dim: Number of input channels.
        output_dim: Number of output channels.
        filter_size: Convolution kernel width.
        inputs: Tensor of shape ``(batch_size, input_dim, width)``.
        he_init: Use He initialization if True, else Glorot initialization.
        mask_type: Optional ``(mode, n_channels)`` tuple for causal masking.
        stride: Convolution stride.
        weightnorm: Override default weight normalization flag.
        biases: Add learnable bias term if True.
        gain: Multiplier applied to initial filter weights.

    Returns:
        Tensor of shape ``(batch_size, output_dim, out_width)``.
    """
    _validate_conv1d_args(name, input_dim, output_dim, filter_size, stride, mask_type)

    import tensorflow.compat.v1 as tf

    with tf.name_scope(name):
        mask = None
        if mask_type is not None:
            mode, mask_n_channels = mask_type
            mask = _build_mask(
                filter_size, input_dim, output_dim, mode, mask_n_channels
            )

        def uniform(stdev: float, size: tuple[int, ...]) -> np.ndarray:
            limit = stdev * np.sqrt(3.0)
            return np.random.uniform(low=-limit, high=limit, size=size).astype(
                np.float32
            )

        fan_in = input_dim * filter_size
        fan_out = output_dim * filter_size / stride

        if mask_type is not None:  # only approximately correct
            fan_in /= 2.0
            fan_out /= 2.0

        if he_init:
            filters_stdev = np.sqrt(4.0 / (fan_in + fan_out))
        else:
            filters_stdev = np.sqrt(2.0 / (fan_in + fan_out))

        filter_values = uniform(filters_stdev, (filter_size, input_dim, output_dim))
        filter_values *= gain

        filters = lib.param(name + ".Filters", filter_values)

        if weightnorm is None:
            weightnorm = _default_weightnorm
        if weightnorm:
            norm_values = np.sqrt(np.sum(np.square(filter_values), axis=(0, 1)))
            target_norms = lib.param(name + ".g", norm_values)
            with tf.name_scope("weightnorm"):
                norms = tf.sqrt(
                    tf.reduce_sum(tf.square(filters), axis=[0, 1]) + _WEIGHTNORM_EPS
                )
                filters = filters * (target_norms / norms)

        if mask is not None:
            with tf.name_scope("filter_mask"):
                filters = filters * mask

        if _data_format == "NCW":
            # Native NCW avoids 2 transpose kernels per Conv1D on cuDNN/GPU towers
            # while keeping filter shape (width, in_channels, out_channels) unchanged.
            result = tf.nn.conv1d(
                input=inputs,
                filters=filters,
                stride=stride,
                padding="SAME",
                data_format="NCW",
            )
            if biases:
                _biases = lib.param(
                    name + ".Biases",
                    np.zeros([output_dim], dtype=np.float32),
                )
                result = result + tf.reshape(_biases, [1, output_dim, 1])
            return result

        # Safe CPU/default path: transpose NCW -> NWC around conv1d.
        inputs_nwc = tf.transpose(inputs, [0, 2, 1])
        result_nwc = tf.nn.conv1d(
            input=inputs_nwc,
            filters=filters,
            stride=stride,
            padding="SAME",
            data_format="NWC",
        )

        if biases:
            _biases = lib.param(
                name + ".Biases",
                np.zeros([output_dim], dtype=np.float32),
            )
            result_nwc = result_nwc + _biases

        return tf.transpose(result_nwc, [0, 2, 1])
