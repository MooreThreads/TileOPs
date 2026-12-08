"""Identify the MUSA Triton build with FLA compiler fixes."""


def has_fixed_fla_triton() -> bool:
    from triton import __version__

    return __version__ == "3.6.0+musa5.3.0"
