"""Initialize MuFFT 1.12.0 before Torch registers its plan-cache destructor."""

import ctypes
import sys


def initialize_before_torch() -> None:
    """Make Torch release its plans before MuFFT tears down its lazy handle registry."""
    library = ctypes.CDLL("libmufft.so.1")
    library.mufftGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    version = ctypes.c_int()
    status = library.mufftGetVersion(ctypes.byref(version))
    if status:
        raise RuntimeError(f"mufftGetVersion failed: {status}")
    if version.value != 11200:
        return
    if "torch_musa" in sys.modules:
        raise RuntimeError("MuFFT must be initialized before importing torch_musa")

    runtime = ctypes.CDLL("libmusart.so.5")
    runtime.musaSetDevice.argtypes = [ctypes.c_int]
    status = runtime.musaSetDevice(0)
    if status:
        raise RuntimeError(f"musaSetDevice failed: {status}")

    library.mufftCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    library.mufftDestroy.argtypes = [ctypes.c_void_p]
    handle = ctypes.c_void_p()
    status = library.mufftCreate(ctypes.byref(handle))
    if status:
        raise RuntimeError(f"mufftCreate failed: {status}")
    status = library.mufftDestroy(handle)
    if status:
        raise RuntimeError(f"mufftDestroy failed: {status}")
