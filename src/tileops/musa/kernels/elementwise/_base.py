"""What every MUSA elementwise kernel overrides."""

from tileops._kernels.elementwise._base import BinaryKernel
from tileops._kernels.elementwise._broadcast import BroadcastPlan, register_broadcast_plan
from tileops._kernels.elementwise._builders import make_binary_explicit
from tileops._kernels.elementwise._op_body import register_op_func


class MusaKernel:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    @property
    def default_config(self):
        config = super().default_config
        n_total = getattr(self, "N_total", None)
        if n_total:
            threads = config.get("threads", 1)
            num_per_thread = config.get("num_per_thread", 1)
            block = threads * num_per_thread
            if block > n_total or n_total % block:
                threads = next(t for t in range(min(128, n_total), 0, -1) if n_total % t == 0)
                config.update(threads=threads, num_per_thread=1)
            elif n_total // block <= self.build_target.sm_count:
                # A row with less than a block an SM is the length of the launch itself,
                # and only the blocks that carry elements count: at four elements a thread,
                # 32x240 hardsigmoid runs 15 blocks on 60 SMs. One element a thread covers
                # them and lands the row on the launch's floor -- 3.3 us against 2.5 for
                # 32x240 and 32x960 in one process -- and every one of the four report
                # rows gains on its baseline.
                config.update(num_per_thread=1)
        return config

    def _build_kernel(self):
        if not isinstance(self, BinaryKernel) or self.strategy != "explicit_parallel":
            return super()._build_kernel()
        if not self.stage_broadcast or self.row_broadcast_inner is None:
            return super()._build_kernel()

        plan = register_broadcast_plan(
            BroadcastPlan(self.coalesced_shape, self.a_strides, self.b_strides)
        )
        op = register_op_func(*self._get_effective_op_func())

        def build(threads, num_per_thread):
            stage = threads * num_per_thread <= self.row_broadcast_inner
            return make_binary_explicit(
                self.N_total,
                self.dtype_str,
                op,
                plan,
                self.a_numel,
                self.b_numel,
                self.output_plan.kernel_output_dtype,
                self.CSRC_HEADERS,
                stage,
                self.bias_rows,
                self._resident_threads(),
            )(threads, num_per_thread)

        return build
