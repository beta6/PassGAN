"""Lightweight TensorFlow v1-compatible parameter registry and helpers."""

from __future__ import annotations

import contextlib
from typing import Any, Mapping, MutableMapping

_params: MutableMapping[str, Any] = {}
_param_aliases: MutableMapping[Any, Any] = {}


def _get_tf():
    import tensorflow.compat.v1 as tf

    return tf


def param(name: str, *args: Any, **kwargs: Any) -> Any:
    """Create or retrieve a named TensorFlow variable with optional aliasing.

    This preserves variable names expected by legacy PassGAN checkpoints
    (e.g., ``Generator.Input.W``, ``Discriminator.1.1.Filters``).
    """
    if not isinstance(name, str) or not name:
        raise ValueError("Parameter name must be a non-empty string.")

    if name not in _params:
        tf = _get_tf()
        kwargs = dict(kwargs)
        kwargs["name"] = name
        name_scope_fn = getattr(tf, "name_scope", None)
        scope_ctx = name_scope_fn(None) if callable(name_scope_fn) else contextlib.nullcontext()
        with scope_ctx:
            variable = tf.Variable(*args, **kwargs)
        variable.param = True
        _params[name] = variable

    result = _params[name]
    visited: set[int] = set()
    while True:
        try:
            key_in_aliases = result in _param_aliases
        except TypeError:
            # TensorFlow v1 Variables are hashable; non-hashable stubs cannot be aliased.
            break
        if not key_in_aliases:
            break
        obj_id = id(result)
        if obj_id in visited:
            raise ValueError(f"Circular parameter alias detected for parameter {name!r}.")
        visited.add(obj_id)
        result = _param_aliases[result]
    return result


def params_with_name(name: str) -> list[Any]:
    """Return all registered parameters whose name contains ``name``."""
    if not isinstance(name, str):
        raise TypeError("name must be a string.")
    return [p for n, p in _params.items() if name in n]


def delete_all_params() -> None:
    """Clear all registered parameters from the global registry."""
    _params.clear()


def alias_params(replace_dict: Mapping[Any, Any]) -> None:
    """Register parameter aliases mapping old parameter objects to new ones."""
    for old, new in replace_dict.items():
        if old is new:
            raise ValueError("Cannot alias a parameter to itself.")
        _param_aliases[old] = new


def delete_param_aliases() -> None:
    """Clear all registered parameter aliases."""
    _param_aliases.clear()


def print_model_settings(locals_: Mapping[str, Any]) -> None:
    """Print uppercase scalar settings from a local variable mapping."""
    print("Uppercase local vars:")
    excluded = {"T", "SETTINGS", "ALL_SETTINGS"}
    all_vars = sorted(
        (k, v) for k, v in locals_.items() if k.isupper() and k not in excluded
    )
    for var_name, var_value in all_vars:
        print(f"\t{var_name}: {var_value}")


def print_model_settings_dict(settings: Mapping[str, Any]) -> None:
    """Print settings from a dictionary in sorted key order."""
    print("Settings dict:")
    for var_name, var_value in sorted(settings.items()):
        print(f"\t{var_name}: {var_value}")
