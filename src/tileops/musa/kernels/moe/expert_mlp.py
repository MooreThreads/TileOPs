"""MP31 TileLang schedules for the expert MLP projections."""

import functools

import torch

from tileops.backend._dispatch import device_facts_of
from tileops.musa.kernels.moe.grouped_gemm_tma import grouped_gemm, schedule_program

_BLOCK_M, _BLOCK_N, _BLOCK_K, _THREADS = 32, 256, 64, 128
_GATE_STAGES, _DOWN_STAGES = 2, 3
_TALL_M, _TALL_STAGES, _TALL_THREADS = 256, 2, 512
_DECODE_GATE_TILE = (16, 128, 128, 2, 128)


@functools.lru_cache(maxsize=32)
def _programs(groups, hidden, ffn, dtype):
    route = schedule_program(groups, _BLOCK_M, hidden, dtype, 0, groups)
    gate = grouped_gemm(
        groups,
        2 * ffn,
        hidden,
        dtype,
        dtype,
        "silu_and_mul",
        panel=groups,
        tile=(_BLOCK_M, _BLOCK_N, _BLOCK_K, _GATE_STAGES, _THREADS),
    )().gemm
    down = grouped_gemm(
        groups,
        hidden,
        ffn,
        dtype,
        dtype,
        panel=groups,
        tile=(_BLOCK_M, _BLOCK_N, _BLOCK_K, _DOWN_STAGES, _THREADS),
    )().gemm
    return route, gate, down


def try_expert_mlp(layout, activation, data, gate_up, down, ends, *, out, b_gate_up, b_down):
    """Run the short-row TME schedule when it is legal and has enough work to fill MP31.

    ``None`` leaves the operation to its existing grouped GEMM delegates. This entry is
    only called after ``Op._execute`` validates the signature and overlap and aligns buffers.
    Average expert rows must make good use of a short row tile, and four warps' worth of
    experts bound the routing kernel's serial walk per tile.
    """
    if (
        layout.selection_key != "tight_physical_psum"
        or activation != "silu_and_mul"
        or b_gate_up is not None
        or b_down is not None
    ):
        return None

    rows = data.shape[0]
    groups, hidden, ffn = down.shape
    if hidden % _BLOCK_N or ffn % _BLOCK_N:
        return None
    itemsize = data.element_size()
    if max(groups * 2 * ffn * hidden, rows * max(ffn, hidden)) * itemsize >= 1 << 32:
        return None

    if not _BLOCK_M * groups <= rows < 2 * _BLOCK_M * groups or groups > 4 * 32:
        return None

    facts = device_facts_of(data.device)
    smem = (
        itemsize
        * _BLOCK_K
        * max(_GATE_STAGES * (_BLOCK_M + 2 * _BLOCK_N), _DOWN_STAGES * (_BLOCK_M + _BLOCK_N))
    )
    tiles = (rows // _BLOCK_M) * (min(ffn, hidden) // _BLOCK_N)
    if facts.arch != 31 or smem > facts.smem_budget or tiles < 4 * facts.sm_count:
        return None

    dtype = str(data.dtype).removeprefix("torch.")
    route, gate, project_down = _programs(groups, hidden, ffn, dtype)
    schedule = torch.empty(
        ((rows + _BLOCK_M - 1) // _BLOCK_M + groups, 4), dtype=torch.int32, device=data.device
    )
    activated = data.new_empty((rows, ffn))
    output = data.new_empty((rows, hidden)) if out is None else out
    route(data, ends, schedule)
    gate(data, gate_up, schedule, activated)
    project_down(activated, down, schedule, output)
    return output


@functools.lru_cache(maxsize=32)
def _tall_down_program(groups, hidden, ffn, dtype):
    return grouped_gemm(
        groups,
        hidden,
        ffn,
        dtype,
        dtype,
        panel=groups,
        pair_rows=False,
        tile=(_TALL_M, _BLOCK_N, _BLOCK_K, _TALL_STAGES, _TALL_THREADS),
    )()


def try_tall_down(layout, activated, weight, ends, *, out, bias):
    """Use a tall TME tile for unbiased down projections at the checked eager seam."""
    if layout.selection_key != "tight_physical_psum" or bias is not None:
        return None

    rows = activated.shape[0]
    groups, hidden, ffn = weight.shape
    if hidden % _BLOCK_N or ffn % _BLOCK_K or rows < _TALL_M * groups or groups > 4 * 32:
        return None

    itemsize = activated.element_size()
    if max(weight.numel(), rows * max(hidden, ffn)) * itemsize >= 1 << 32:
        return None

    facts = device_facts_of(activated.device)
    smem = itemsize * _TALL_STAGES * _BLOCK_K * (_TALL_M + _BLOCK_N)
    tiles = (rows // _TALL_M) * (hidden // _BLOCK_N)
    if facts.arch != 31 or smem > facts.smem_budget or tiles < 4 * facts.sm_count:
        return None

    dtype = str(activated.dtype).removeprefix("torch.")
    project_down = _tall_down_program(groups, hidden, ffn, dtype)
    output = activated.new_empty((rows, hidden)) if out is None else out
    project_down(activated, weight, ends, output)
    return output


@functools.lru_cache(maxsize=32)
def _decode_gate_program(groups, hidden, ffn, dtype, panel):
    return grouped_gemm(
        groups,
        2 * ffn,
        hidden,
        dtype,
        dtype,
        "silu_and_mul",
        panel=panel,
        tile=_DECODE_GATE_TILE,
    )()


def try_decode_gate_up(layout, activation, data, weight, ends, *, bias):
    """Use deeper TME transfers for long reductions over short expert row tiles."""
    if (
        layout.selection_key != "tight_physical_psum"
        or activation != "silu_and_mul"
        or bias is not None
    ):
        return None

    block_m, block_n, block_k, stages, _threads = _DECODE_GATE_TILE
    rows = data.shape[0]
    groups, cols, hidden = weight.shape
    ffn = cols // 2
    if (
        not block_m * groups <= rows < 2 * block_m * groups
        or ffn % block_n
        or hidden % block_k
        or hidden < 16 * block_k
    ):
        return None

    itemsize = data.element_size()
    max_address = (1 << 32) - 1
    if rows * max(hidden, ffn) * itemsize > max_address:
        return None
    panel_limit = min(groups, 2 * 32, max_address // (cols * hidden * itemsize))
    panel = next((size for size in range(panel_limit, 0, -1) if groups % size == 0), 0)
    if not panel or groups > 8 * panel:
        return None

    facts = device_facts_of(data.device)
    smem = itemsize * stages * block_k * (block_m + 2 * block_n)
    tiles = (rows // (block_m * (groups // panel))) * (ffn // block_n)
    if facts.arch != 31 or smem > facts.smem_budget or tiles < 4 * facts.sm_count:
        return None

    dtype = str(data.dtype).removeprefix("torch.")
    project_gate = _decode_gate_program(groups, hidden, ffn, dtype, panel)
    activated = data.new_empty((rows, ffn))
    project_gate(data, weight, ends, activated)
    return activated
