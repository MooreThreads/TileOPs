"""Baseline imports without MUSA compatibility adapters."""

from importlib import import_module


def resolve_name(module, name):
    for component in name.split("."):
        module = getattr(module, component, None)
        if module is None:
            break
    return module


def import_fla_gdn():
    return import_module("fla.ops.gated_delta_rule")


def import_fla_kda():
    return import_module("fla.ops.kda")
