__all__ = ["MusaConvolutionKernel", "conv_tile", "fill_sms", "pointwise_tile"]


def conv_tile(getter):
    """Return the config the implicit-GEMM Conv2d runs under on MUSA.

    Its contraction gathers ``block_k`` taps for each of ``block_n`` output positions
    with one scalar load apiece, so a block waits on that gather rather than on the
    tensor cores; a narrower tile and more warps hide it. On the manifest shapes, the
    shared 64-wide tile at 128 threads takes 0.248 ms against 0.078 at 32 wide and 256
    threads on stage-down-3x3, 4.11 against 1.12 on deeplabv3-aspp's dilation-12
    windows, 0.040 against 0.018 on stem and 2.19 against 1.72 on highres, with the
    results unchanged. Every generic shape wins, so the tile is fixed rather than
    narrowed by the grid alone the way ``fill_sms`` does for the 1d family.
    """

    def default_config(self):
        cfg = dict(getter(self))
        cfg.update(block_n=32, threads=256)
        return cfg

    return property(default_config)


def pointwise_tile(getter):
    """Return the config the 1x1 (pointwise) Conv2d runs under on MUSA.

    A pointwise block stages both operands with a tile copy and contracts them on the
    tensor cores, so it is not waiting on a gather the way :func:`conv_tile` is: where
    the shared 64x64 tile already fills the device, it is the better one, and it keeps
    the 128 threads it asks for (resnet-1x1: 0.012 ms against 0.013 at 32 wide and 256
    threads). Where the grid is short -- classifier-1x1's 49 positions by 2048 channels
    leave 32 blocks on 60 SMs -- a 32-wide tile at 256 threads takes 0.040 ms against
    0.101, and late-stage-1x1 0.015 against 0.026. The threshold is two blocks an SM,
    the point where one block's stall has another to cover it.
    """

    def default_config(self):
        cfg = dict(getter(self))
        call = self.call
        blocks = -(-call.out_hw // cfg["block_n"]) * -(-call.c_out // cfg["block_m"]) * call.n
        if blocks >= 2 * self.build_target.sm_count:
            return cfg
        cfg.update(block_n=32, threads=256)
        return cfg

    return property(default_config)


def fill_sms(getter):
    """Shrink a conv output tile until its grid fills the device's SMs.

    The shared default is 64x128, sized for a long row. A short, deep row (591 outputs
    by 256 channels, encodec-deep) leaves 20 blocks on 60 SMs: 32x64 gives 76 and takes
    0.159 ms against 0.385. Tuning would find it, but the shared search compiles dozens
    of candidates per case; this picks by the grid alone.
    """

    def default_config(self):
        cfg = dict(getter(self))
        call = self.call
        sm = self.build_target.sm_count
        for block_m, block_n in ((64, 128), (64, 64), (32, 64), (16, 64)):
            blocks = -(-call.c_out // block_m) * -(-call.out_l // block_n) * call.n
            if blocks >= sm:
                cfg.update(block_m=block_m, block_n=block_n)
                return cfg
        cfg.update(block_m=16, block_n=64)
        return cfg

    return property(default_config)


class MusaConvolutionKernel:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def request_tune(self) -> None:
        # The shared search compiles dozens of candidates per case, most of them the
        # long-row tiles a short row cannot use. ``fill_sms`` picks by the grid instead.
        return None
