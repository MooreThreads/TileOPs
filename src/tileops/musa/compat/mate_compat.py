"""Adapt the MATE FlashInfer wrapper on MUSA."""

from functools import cache, wraps
from importlib import import_module
from unittest.mock import patch

import torch


def _import_wrapper(module, device):
    import tilelang

    pass_key = "TL_ENABLE_FMA_CONTRACTION"
    if torch.musa.get_device_capability(device) != (3, 1) or hasattr(
        tilelang.PassConfigKey, pass_key
    ):
        return import_module(module)

    option = "tl.enable_fma_contraction"
    with patch.object(tilelang.PassConfigKey, pass_key, option, create=True):
        imported = import_module(module)
        backward = import_module("mate.flash_attention.tilelang.mp32._flash_attention_bwd_d128")
        backward.D128_JIT_PASS_CONFIGS.pop(option, None)
    return imported


@cache
def _adapt_flashinfer(device):
    flashinfer = _import_wrapper("flashinfer", device)
    original_bmm_fp8 = flashinfer.bmm_fp8

    @wraps(original_bmm_fp8)
    def bmm_fp8(*args, **kwargs):
        if kwargs.get("backend") == "cudnn":
            kwargs["backend"] = "mudnn"
        return original_bmm_fp8(*args, **kwargs)

    flashinfer.bmm_fp8 = bmm_fp8


def import_mate_wrapper(module, device):
    if module.partition(".")[0] == "flashinfer":
        _adapt_flashinfer(device)
        return import_module(module)
    return _import_wrapper(module, device)
