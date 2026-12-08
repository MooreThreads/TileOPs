"""Install the active MUSA compatibility modules."""

from tileops.musa.compat import torch_compat


def install_musa_compat() -> None:
    torch_compat.install()
