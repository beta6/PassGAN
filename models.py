"""PassGAN ResNet WGAN-GP Generator and Discriminator definitions.

Uses TensorFlow v1-compatible variable names so existing pretrained checkpoints
(``pretrained``, ``commonu11``, ``csho10``) load without conversion.
"""

from __future__ import annotations

from typing import Optional

import tflib as lib
import tflib.ops.conv1d
import tflib.ops.linear

LATENT_DIM = 128
NUM_RES_BLOCKS = 5
RES_SCALE = 0.3
KERNEL_SIZE = 5


def _get_tf():
    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    return tf


def _validate_positive(**kwargs: int) -> None:
    for name, value in kwargs.items():
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer (got {value!r}).")


def ResBlock(name: str, inputs, dim: int):
    """Residual block with two 1D convolutions and ReLU pre-activations."""
    _validate_positive(dim=dim)
    tf = _get_tf()

    output = tf.nn.relu(inputs)
    output = lib.ops.conv1d.Conv1D(name + ".1", dim, dim, KERNEL_SIZE, output)
    output = tf.nn.relu(output)
    output = lib.ops.conv1d.Conv1D(name + ".2", dim, dim, KERNEL_SIZE, output)
    return inputs + (RES_SCALE * output)


def Generator(
    n_samples: int,
    seq_len: int,
    layer_dim: int,
    output_dim: int,
    prev_outputs: Optional[object] = None,
):
    """Build the PassGAN generator mapping Gaussian noise to character probabilities."""
    del prev_outputs  # retained for signature compatibility
    _validate_positive(
        n_samples=n_samples,
        seq_len=seq_len,
        layer_dim=layer_dim,
        output_dim=output_dim,
    )
    tf = _get_tf()

    output = make_noise(shape=[n_samples, LATENT_DIM])
    output = lib.ops.linear.Linear(
        "Generator.Input", LATENT_DIM, seq_len * layer_dim, output
    )
    output = tf.reshape(output, [-1, layer_dim, seq_len])
    for i in range(1, NUM_RES_BLOCKS + 1):
        output = ResBlock(f"Generator.{i}", output, layer_dim)
    output = lib.ops.conv1d.Conv1D("Generator.Output", layer_dim, output_dim, 1, output)
    output = tf.transpose(output, [0, 2, 1])
    output = softmax(output, output_dim)
    return output


def Discriminator(inputs, seq_len: int, layer_dim: int, input_dim: int):
    """Build the PassGAN critic scoring sequences of character probabilities."""
    _validate_positive(seq_len=seq_len, layer_dim=layer_dim, input_dim=input_dim)
    tf = _get_tf()

    output = tf.transpose(inputs, [0, 2, 1])
    output = lib.ops.conv1d.Conv1D(
        "Discriminator.Input", input_dim, layer_dim, 1, output
    )
    for i in range(1, NUM_RES_BLOCKS + 1):
        output = ResBlock(f"Discriminator.{i}", output, layer_dim)
    output = tf.reshape(output, [-1, seq_len * layer_dim])
    output = lib.ops.linear.Linear(
        "Discriminator.Output", seq_len * layer_dim, 1, output
    )
    return output


def softmax(logits, num_classes: int):
    """Apply softmax along the final (character vocabulary) dimension."""
    _validate_positive(num_classes=num_classes)
    tf = _get_tf()
    return tf.reshape(
        tf.nn.softmax(tf.reshape(logits, [-1, num_classes])),
        tf.shape(logits),
    )


def make_noise(shape):
    """Sample standard normal latent noise of the given shape."""
    tf = _get_tf()
    return tf.random.normal(shape)
