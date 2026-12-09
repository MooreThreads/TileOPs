"""Install the active MUSA compatibility modules."""

from tileops.musa.compat import torch_compat
from tileops.musa.compat.triton import install_fpclass_compat, install_sdk_toolchain_compat


def install_musa_compat() -> None:
    torch_compat.install()
    install_fpclass_compat()
    install_sdk_toolchain_compat()
