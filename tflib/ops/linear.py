"""Fully-connected linear layer compatible with modern TensorFlow and legacy checkpoints."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

import tflib as lib

_default_weightnorm = False
_weights_stdev: Optional[float] = None
_WEIGHTNORM_EPS = 1e-12


def enable_default_weightnorm() -> None:
    """Enable weight normalization by default for Linear layers."""
    global _default_weightnorm
    _default_weightnorm = True


def disable_default_weightnorm() -> None:
    """Disable weight normalization by default for Linear layers."""
    global _default_weightnorm
    _default_weightnorm = False


def set_weights_stdev(weights_stdev: float) -> None:
    """Override standard deviation for uniform weight initialization."""
    if weights_stdev <= 0:
        raise ValueError(f"weights_stdev must be positive (got {weights_stdev}).")
    global _weights_stdev
    _weights_stdev = float(weights_stdev)


def unset_weights_stdev() -> None:
    """Clear custom weight initialization standard deviation override."""
    global _weights_stdev
    _weights_stdev = None


def _init_weights(
    input_dim: int,
    output_dim: int,
    initialization: Any,
    gain: float,
) -> np.ndarray:
    def uniform(stdev: float, size: tuple[int, ...]) -> np.ndarray:
        effective_stdev = _weights_stdev if _weights_stdev is not None else stdev
        limit = effective_stdev * np.sqrt(3.0)
        return np.random.uniform(low=-limit, high=limit, size=size).astype(np.float32)

    if initialization == "lecun":
        weight_values = uniform(np.sqrt(1.0 / input_dim), (input_dim, output_dim))
    elif initialization is None or initialization == "glorot":
        weight_values = uniform(
            np.sqrt(2.0 / (input_dim + output_dim)), (input_dim, output_dim)
        )
    elif initialization == "he":
        weight_values = uniform(np.sqrt(2.0 / input_dim), (input_dim, output_dim))
    elif initialization == "glorot_he":
        weight_values = uniform(
            np.sqrt(4.0 / (input_dim + output_dim)), (input_dim, output_dim)
        )
    elif initialization == "orthogonal":
        flat_shape = (input_dim, output_dim)
        a = np.random.normal(0.0, 1.0, flat_shape)
        u, _, v = np.linalg.svd(a, full_matrices=False)
        q = u if u.shape == flat_shape else v
        weight_values = q.reshape((input_dim, output_dim)).astype(np.float32)
    elif (
        isinstance(initialization, (tuple, list))
        and len(initialization) == 2
        and initialization[0] == "uniform"
    ):
        bound = float(initialization[1])
        if bound < 0:
            raise ValueError(f"Uniform initialization bound must be >= 0 (got {bound}).")
        weight_values = np.random.uniform(
            low=-bound, high=bound, size=(input_dim, output_dim)
        ).astype(np.float32)
    else:
        raise ValueError(f"Invalid initialization: {initialization!r}")

    return weight_values * gain


def Linear(
    name: str,
    input_dim: int,
    output_dim: int,
    inputs,
    biases: bool = True,
    initialization: Any = None,
    weightnorm: Optional[bool] = None,
    gain: float = 1.0,
):
    """Apply an affine linear transformation to the last dimension of ``inputs``.

    Args:
        name: Variable name prefix (preserved for checkpoint compatibility).
        input_dim: Input feature dimension.
        output_dim: Output feature dimension.
        inputs: Input tensor whose last dimension equals ``input_dim``.
        biases: Add learnable bias vector if True.
        initialization: One of ``None``, ``'lecun'``, ``'glorot'``, ``'he'``,
            ``'glorot_he'``, ``'orthogonal'``, or ``('uniform', bound)``.
        weightnorm: Override default weight normalization flag.
        gain: Multiplier applied to initial weights.

    Returns:
        Transformed tensor with last dimension equal to ``output_dim``.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string.")
    if input_dim <= 0 or output_dim <= 0:
        raise ValueError(
            f"input_dim and output_dim must be positive (got {input_dim}, {output_dim})."
        )

    import tensorflow.compat.v1 as tf

    with tf.name_scope(name):
        weight_values = _init_weights(input_dim, output_dim, initialization, gain)
        weight = lib.param(name + ".W", weight_values)

        if weightnorm is None:
            weightnorm = _default_weightnorm
        if weightnorm:
            norm_values = np.sqrt(np.sum(np.square(weight_values), axis=0))
            target_norms = lib.param(name + ".g", norm_values)
            with tf.name_scope("weightnorm"):
                norms = tf.sqrt(
                    tf.reduce_sum(tf.square(weight), axis=[0]) + _WEIGHTNORM_EPS
                )
                weight = weight * (target_norms / norms)

        if inputs.shape.ndims == 2:
            result = tf.matmul(inputs, weight)
        else:
            reshaped_inputs = tf.reshape(inputs, [-1, input_dim])
            result = tf.matmul(reshaped_inputs, weight)
            output_shape = tf.concat([tf.shape(inputs)[:-1], [output_dim]], axis=0)
            result = tf.reshape(result, output_shape)

        if biases:
            result = tf.nn.bias_add(
                result,
                lib.param(
                    name + ".b",
                    np.zeros((output_dim,), dtype=np.float32),
                ),
            )

        return result
