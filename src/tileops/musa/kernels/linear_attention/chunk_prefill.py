import torch

from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.linear_attention.chunk_plan import CHUNK_SIZE, launch_plan, packed_offsets
from tileops.musa.kernels.linear_attention.chunk_plan import scan_value_tile
from tileops.musa.kernels.linear_attention.gdn.prefill_prepare import (
    prefill_blocksolve_A_bthd_tl,
    prefill_chunk_local_cumsum_bthd_tl,
)
from tileops.musa.kernels.linear_attention.gdn.prepare_head import dense_head_prepare


def split_prepare_enabled(call):
    """Use split FP32 Gram preparation for the measured KDA gate and grid ranges."""
    total = call.batch * call.seq_len
    chunks = (
        GroupTiling(call.sequences, CHUNK_SIZE).tile_upper_bound(total)
        if call.varlen
        else call.batch * (-(-call.seq_len // CHUNK_SIZE))
    )
    if call.gate_in_kernel:
        limit = 24576 if call.lower_bound is not None else 8192
        dtypes = (torch.bfloat16,)
    else:
        limit = 66048
        dtypes = (torch.bfloat16, torch.float16)
    return (
        call.arch == 31
        and call.dtype in dtypes
        and call.dim_k == call.dim_v == 128
        and call.l2norm
        and chunks * call.value_heads <= limit
    )


def solve_program(call, num_sequences, offsets_dtype, *, gate_mode):
    """The block solve that forms each chunk's inverse ahead of a head-gate or ungated scan."""
    solve = prefill_blocksolve_A_bthd_tl
    dense_head_gram = gate_mode == "head" and not call.varlen and not call.l2norm
    if dense_head_gram or (call.varlen and call.dtype in (torch.float16, torch.bfloat16)):
        from tileops.musa.kernels.linear_attention.deltanet_chunk_biggram import (
            prefill_blocksolve_A_bthd_tl as solve,
        )
    return solve(
        call.batch * call.seq_len,
        num_sequences,
        call.value_heads,
        call.heads,
        CHUNK_SIZE,
        call.dim_k,
        str(call.dtype).removeprefix("torch."),
        str(offsets_dtype).removeprefix("torch."),
        use_gate=gate_mode == "head",
        l2norm=call.l2norm,
        beta_sigmoid=call.beta_sigmoid,
        allow_neg_eigval=call.allow_neg_eigval,
        uniform_seq_len=call.seq_len if dense_head_gram else 0,
        musa=call.device is not None and call.device.type == "musa",
    )


def chunk_programs(config, call, gate_mode, num_sequences, initial_state, offsets_dtype):
    """The programs one chunked prefill launch runs: the gate cumsum, the block solve, the
    chunk preparation and the scan, ``None`` for a pass the gate mode skips.

    A ``Kernel.program`` build: *config* is unread, and the rest are the launch's facts.
    """
    gate = solve = None
    if gate_mode == "head":
        gate = CompiledProgram(
            prefill_chunk_local_cumsum_bthd_tl(
                call.batch * call.seq_len,
                num_sequences,
                call.value_heads,
                CHUNK_SIZE,
                str(call.dtype).removeprefix("torch."),
                str(offsets_dtype).removeprefix("torch."),
                call.gate_in_kernel,
            )
        )
    if gate_mode != "channel":
        solve = CompiledProgram(
            solve_program(call, num_sequences, offsets_dtype, gate_mode=gate_mode)
        )
    prepare, scan = build_programs(
        call,
        num_sequences,
        gate_mode=gate_mode,
        initial_state=initial_state,
        dense=not call.varlen,
    )
    return gate, solve, prepare, scan


def _musa_scan_plan(call, gate_mode, dense, sequences, total, value_tile):
    if call.arch not in (31, 32):
        return (value_tile if call.arch == 90 else min(CHUNK_SIZE, value_tile)), 256, False

    can_hold_state = value_tile == call.dim_v
    value_tile = min(CHUNK_SIZE, value_tile)
    if gate_mode == "channel" or call.dim_k != 2 * CHUNK_SIZE or call.dim_k != call.dim_v:
        return value_tile, 256, False

    sm_count = call.sm_count
    state_blocks = sequences * call.value_heads
    tokens_per_step = sequences * CHUNK_SIZE
    chunks = (total + tokens_per_step - 1) // tokens_per_step
    fills_wave = sm_count <= state_blocks <= 2 * sm_count
    if can_hold_state and not dense and fills_wave and chunks <= 32:
        if call.state_v_first and gate_mode == "head" and total % CHUNK_SIZE:
            return call.dim_v, 1024, True
        if not call.state_v_first:
            if gate_mode == "none" and call.arch == 31 and call.dtype == torch.bfloat16:
                return call.dim_v, 1024, False
            return call.dim_v, 512, False

    if call.state_v_first:
        if (
            can_hold_state
            and dense
            and 4 * state_blocks >= sm_count >= 2 * state_blocks
            and 32 <= chunks <= 128
        ):
            return call.dim_v, 512, False
        return value_tile, 256, False

    if dense:
        if (4 * state_blocks <= sm_count and chunks >= 32) or (
            2 * state_blocks <= sm_count and chunks >= 3 * sm_count // 4
        ):
            return value_tile, 512, False
    else:
        split_blocks = state_blocks * (call.dim_v // value_tile)
        if split_blocks <= 3 * sm_count and 32 <= chunks <= 96:
            return value_tile, 512, False
    return value_tile, 256, False


def build_programs(call, num_sequences, *, gate_mode, initial_state=True, dense=False):
    from tileops.musa.kernels.linear_attention.kda.chunk_programs import (
        chunk_prepare_program,
        chunk_scan_program,
    )

    total = call.batch * call.seq_len
    plan = launch_plan(call.dim_k, call.dtype.itemsize, num_sequences, call.smem_budget, call.arch)
    if plan is None:
        raise ValueError(f"{num_sequences} sequences need more shared memory than the device has")
    lean, value_tile = plan
    value_tile = scan_value_tile(
        value_tile,
        call.arch,
        total=total,
        num_seqs=num_sequences,
        value_heads=call.value_heads,
        dim=call.dim_k,
    )
    value_tile, scan_threads, split_output = _musa_scan_plan(
        call, gate_mode, dense, num_sequences, total, value_tile
    )
    dtype = str(call.dtype).removeprefix("torch.")
    prepare_factory = chunk_prepare_program
    split_options = {}
    if gate_mode == "channel" and split_prepare_enabled(call):
        from tileops.musa.kernels.linear_attention.kda.prepare_split import split_prepare_program

        prepare_factory = split_prepare_program
        split_options["musa"] = call.arch in (31, 32)
        if dense:
            # Equal-length sequences have a known chunk count; packed ones bound it.
            split_options["grid_chunks"] = call.batch * -(-call.seq_len // CHUNK_SIZE)
    if gate_mode == "head" and dense and not (call.l2norm or call.beta_sigmoid):
        prepare = dense_head_prepare.compile(
            call.batch, call.seq_len, call.heads, call.value_heads, call.dim_k, call.scale, dtype
        )
    else:
        prepare = prepare_factory(
            call.heads,
            call.value_heads,
            call.dim_k,
            call.dim_v,
            CHUNK_SIZE,
            dtype,
            call.scale,
            call.l2norm,
            total,
            num_sequences,
            lean=lean,
            gate_mode=gate_mode,
            beta_sigmoid=call.beta_sigmoid,
            allow_neg_eigval=call.allow_neg_eigval,
            **(
                {
                    "gate_in_kernel": call.gate_in_kernel,
                    "has_dt_bias": call.has_dt_bias,
                    "lower_bound": call.lower_bound,
                }
                if gate_mode == "channel"
                else {}
            ),
            **(
                {"no_swizzle": call.device is not None and call.device.type == "musa"}
                if prepare_factory is chunk_prepare_program
                else {}
            ),
            **split_options,
        )
    prepare = CompiledProgram(prepare)
    if gate_mode == "channel":
        return prepare, _split_scan(call, num_sequences, total, dtype, initial_state)
    split_head_scan = (
        gate_mode == "head"
        and dense
        and not call.state_v_first
        and call.arch == 31
        and call.dtype == torch.bfloat16
        and call.dim_k > CHUNK_SIZE
        and value_tile > 32
        and num_sequences * call.value_heads * (call.dim_v // value_tile) < call.sm_count
    )
    if split_output or split_head_scan:
        from tileops.musa.kernels.linear_attention.kda.chunk_programs import (
            chunk_output_program,
            chunk_state_program,
        )

        if split_head_scan:
            value_tile = min(value_tile, 32)
            scan_threads = 128
        state_scan = CompiledProgram(
            chunk_state_program(
                call.value_heads,
                call.dim_k,
                call.dim_v,
                CHUNK_SIZE,
                dtype,
                total,
                num_sequences,
                value_tile,
                scan_threads,
                arch=call.arch,
                state_v_first=call.state_v_first,
                vector_scan=True,
            )
        )
        output = CompiledProgram(
            chunk_output_program(
                call.value_heads,
                call.dim_k,
                call.dim_v,
                CHUNK_SIZE,
                dtype,
                total,
                num_sequences,
                arch=call.arch,
            )
        )

        def split_scan(w, u, qg, kg, aqk, dec, h0, offsets):
            starts, values, final_state = state_scan(w, u, kg, dec, h0, offsets)
            return output(qg, aqk, starts, values, offsets), final_state

        return prepare, split_scan
    scan = chunk_scan_program(
        call.value_heads,
        call.dim_k,
        call.dim_v,
        CHUNK_SIZE,
        dtype,
        total,
        num_sequences,
        threads=scan_threads,
        value_tile=value_tile,
        state_v_first=call.state_v_first,
    )
    return prepare, CompiledProgram(scan)


def _split_scan(call, num_sequences, total, dtype, initial_state=True):
    """The scan as the state walk over the chunks, forming the outputs in the walk or after it.

    The state walk takes the narrowest value tile whose CTAs fit one wave: a narrower tile
    shortens each CTA's chain of matmuls, a second wave doubles it.

    Forming each chunk's output in the walk saves the output launch and the round trip of
    the chunk states and new values through global memory, but adds the output's products
    to the walk's serial chain, which the chunk-parallel output launch would run beside
    otherwise idle SMs. The longer the sequences, the longer that chain, so the walk takes
    the outputs only when its CTAs already cover a larger share of the SMs.
    """
    from tileops.musa.kernels.linear_attention.kda.chunk_programs import (
        chunk_output_program,
        chunk_state_program,
    )

    value_tile = next(
        (
            width
            for width in (16, 32, 64)
            if (width >= 32 or call.arch not in (31, 32))
            and width <= call.dim_v
            and num_sequences * call.value_heads * (call.dim_v // width) <= call.sm_count
        ),
        call.dim_v,
    )
    if call.arch in (31, 32) and call.dim_v % 32 == 0:
        value_tile = min(value_tile, 32)
    ctas = num_sequences * call.value_heads * (call.dim_v // value_tile)
    chunks = total // (num_sequences * CHUNK_SIZE)
    if call.arch != 90:
        # The crossovers below are set for the SM90 walk only; other architectures keep
        # the chunk-parallel output launch.
        with_output = False
    elif chunks <= 16:
        with_output = True
    elif chunks <= 256:
        with_output = ctas * 4 > call.sm_count
    else:
        with_output = ctas * 2 >= call.sm_count
    threads = 128
    if value_tile == 128 and (with_output or (call.gate_in_kernel and split_prepare_enabled(call))):
        # No narrower tile fits one wave: walk the whole state with two warpgroups.
        threads = 256
    elif with_output and value_tile == 64:
        # Two warpgroups also share the output's products.
        threads = 256
    vector_scan = split_prepare_enabled(call)
    overlap_io = vector_scan and (
        (not call.gate_in_kernel and ctas <= (32 if call.varlen else 16))
        or (call.gate_in_kernel and call.lower_bound is None and not initial_state and ctas <= 16)
    )
    state_scan = chunk_state_program(
        call.value_heads,
        call.dim_k,
        call.dim_v,
        CHUNK_SIZE,
        dtype,
        total,
        num_sequences,
        value_tile,
        threads,
        arch=call.arch,
        with_output=with_output,
        initial_state=initial_state,
        state_v_first=call.state_v_first,
        vector_scan=vector_scan,
        overlap_io=overlap_io,
        overlap_kg=overlap_io
        and (call.varlen or call.gate_in_kernel or 8192 <= call.seq_len <= 32768),
        vector_stores=overlap_io
        and (call.varlen or (call.gate_in_kernel and (call.seq_len <= 4096 or chunks >= 2048))),
    )
    state_scan = CompiledProgram(state_scan)
    if with_output:
        return state_scan
    output = CompiledProgram(
        chunk_output_program(
            call.value_heads,
            call.dim_k,
            call.dim_v,
            CHUNK_SIZE,
            dtype,
            total,
            num_sequences,
            arch=call.arch,
        )
    )

    def scan(w, u, qg, kg, aqk, dec, h0, offsets):
        starts, values, final_state = state_scan(w, u, kg, dec, h0, offsets)
        return output(qg, aqk, starts, values, offsets), final_state

    return scan


def prepare_inputs(call, tensors, *, programs, gate_mode, gate_params=()):
    q, k, v, gate, beta, offsets = tensors
    _, solve, prepare, _ = programs
    if gate_mode == "channel":
        return prepare(q, k, v, gate, beta, offsets, *gate_params)
    from tileops._kernels.linear_attention.chunk_solve import prefill_blocksolve_A_bthd

    inverse, _ = prefill_blocksolve_A_bthd(
        solve, k, gate, beta, offsets, CHUNK_SIZE, l2norm=call.l2norm
    )
    return prepare(q, k, v, gate, beta, offsets, inverse)


def run_chunk_prefill_musa(kernel, call, inputs, *, gate_mode):
    q, k, v, g, beta, state, offsets, a_log, dt_bias = inputs
    total = call.batch * call.seq_len
    offsets = packed_offsets(call.batch, call.seq_len, offsets, q.device)
    num_sequences = offsets.numel() - 1
    q, k, v, beta = (tensor.reshape(1, total, *tensor.shape[2:]) for tensor in (q, k, v, beta))
    initial_state = state is not None or gate_mode != "channel"
    programs = kernel.program(
        chunk_programs, call, gate_mode, num_sequences, initial_state, offsets.dtype
    )
    gate_program, _, _, scan = programs
    if gate_mode == "channel":
        gate = g.reshape(1, total, call.value_heads, call.dim_k)
    elif gate_mode == "none":
        gate = torch.empty((1, total, call.value_heads), dtype=torch.float32, device=q.device)
    elif call.gate_in_kernel:
        gate = gate_program(g.reshape(1, total, call.value_heads), offsets, a_log, dt_bias)
    else:
        gate = gate_program(g.reshape(1, total, call.value_heads), offsets)
    if state is None:
        state = (torch.zeros if initial_state else torch.empty)(
            num_sequences,
            call.value_heads,
            call.dim_k,
            call.dim_v,
            dtype=torch.float32,
            device=q.device,
        )
    gate_params = ()
    if gate_mode == "channel":
        from tileops._kernels.linear_attention.channel_gate import raw_gate_arguments

        gate_params = raw_gate_arguments(call.gate_in_kernel, a_log, dt_bias)
    prepared = prepare_inputs(
        call,
        (q, k, v, gate, beta, offsets),
        programs=programs,
        gate_mode=gate_mode,
        gate_params=gate_params,
    )
    output, final_state = scan(*prepared, state, offsets)
    return output.reshape(call.batch, call.seq_len, call.value_heads, call.dim_v), final_state
