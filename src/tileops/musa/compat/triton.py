"""Identify the MUSA Triton build with FLA compiler fixes."""


def has_fixed_fla_triton() -> bool:
    from triton import __version__

    return __version__ == "3.6.0+musa5.3.0"


def lower_fpclass_f32(ir_text: str) -> str:
    """Lower scalar/vector f32 classification for MTCC versions predating LLVM's intrinsic.

    Classify IEEE bits, including signed zero and the two NaN classes, without
    floating comparisons that fast-math flags could change.
    """
    import re

    pattern = re.compile(
        r"(?m)^(?P<indent>[ \t]*)(?P<result>%[\w.$-]+)\s*=\s*"
        r"(?:(?:tail|musttail|notail)\s+)?call\s+"
        r"(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*"
        r"(?P<ret>i1|<\d+ x i1>)\s+@llvm\.is\.fpclass\.(?:v\d+)?f32\("
        r"(?P<type>float|<\d+ x float>)\s+(?P<value>.+),\s*i32\s+(?P<mask>\d+)\)"
        r"(?P<suffix>[^\n]*)$"
    )

    def lower(match):
        mask = int(match["mask"])
        if mask & ~1023:
            return match[0]
        lanes = 1 if match["type"] == "float" else int(match["type"][1:].split()[0])
        integer = "i32" if lanes == 1 else f"<{lanes} x i32>"
        boolean = match["ret"]
        result = match["result"]
        lines = []
        serial = 0

        def const(value):
            return str(value) if lanes == 1 else "<" + ", ".join([f"i32 {value}"] * lanes) + ">"

        def emit(expression):
            nonlocal serial
            # LLVM numeric IDs cannot acquire a suffix (%47.foo is invalid).
            name = f"%musa_class.{result[1:]}.{serial}"
            serial += 1
            lines.append(f"{match['indent']}{name} = {expression}")
            return name

        bits = emit(f"bitcast {match['type']} {match['value']} to {integer}")
        magnitude = emit(f"and {integer} {bits}, {const(0x7FFFFFFF)}")

        def compare(predicate, value):
            return emit(f"icmp {predicate} {integer} {magnitude}, {const(value)}")

        def both(a, b):
            return emit(f"and {boolean} {a}, {b}")

        classes = []
        if mask & 3:
            nan = compare("ugt", 0x7F800000)
            if mask & 3 == 3:
                classes.append(nan)
            else:
                quiet = emit(f"and {integer} {bits}, {const(0x400000)}")
                kind = emit(f"icmp {'ne' if mask & 2 else 'eq'} {integer} {quiet}, {const(0)}")
                classes.append(both(nan, kind))
        for negative, shift in ((True, 2), (False, 6)):
            # Negative: inf, normal, subnormal, zero; positive: zero, subnormal, normal, inf.
            kinds = (
                ("inf", "normal", "subnormal", "zero")
                if negative
                else ("zero", "subnormal", "normal", "inf")
            )
            for index, kind in enumerate(kinds):
                if not mask & (1 << (shift + index)):
                    continue
                if kind == "inf":
                    category = compare("eq", 0x7F800000)
                elif kind == "zero":
                    category = compare("eq", 0)
                elif kind == "subnormal":
                    category = both(compare("ugt", 0), compare("ult", 0x800000))
                else:
                    category = both(compare("uge", 0x800000), compare("ult", 0x7F800000))
                sign = emit(f"icmp {'slt' if negative else 'sge'} {integer} {bits}, {const(0)}")
                classes.append(both(category, sign))
        value = classes[0] if classes else emit(f"icmp ne {integer} {bits}, {bits}")
        for other in classes[1:]:
            value = emit(f"or {boolean} {value}, {other}")
        lines.append(f"{match['indent']}{result} = or {boolean} {value}, {value}")
        return "\n".join(lines)

    result = pattern.sub(lower, ir_text)
    declarations = re.compile(
        r"(?m)^[ \t]*declare[^\n]*@(llvm\.is\.fpclass\.(?:v\d+)?f32)\([^\n]*\n?"
    )
    return declarations.sub(
        lambda match: "" if result.count("@" + match[1] + "(") == 1 else match[0], result
    )


def install_fpclass_compat() -> None:
    """Extend only the MUSA compiler's existing LLVM compatibility pass."""
    try:
        from triton.backends.musa import compiler
    except ImportError:
        return

    def wrapped(original):
        def rewrite(ir_text):
            return original(lower_fpclass_f32(ir_text))

        rewrite._tileops_fpclass = True
        return rewrite

    # The early pass also fixes scalar classifications before LLVM-14 rewriting;
    # the final pass runs even when the bundled compiler reports LLVM 20.
    for name in ("_rewrite_llvm_is_fpclass_f32", "_rewrite_llvm_scmp_ucmp_to_icmp"):
        original = getattr(compiler, name, None)
        if original is not None and not getattr(original, "_tileops_fpclass", False):
            setattr(compiler, name, wrapped(original))


def install_sdk_toolchain_compat() -> None:
    """Use the installed PH SDK toolchain with the affected Triton wheel.

    Its bundled LLVM 20 lowers precise float division to __mt_div_prec_f32,
    which the LLVM 14 SDK's libdevice does not provide. Select the SDK pair
    before options are hashed, preserving explicit compiler overrides.
    """
    from functools import wraps
    from pathlib import Path

    if not has_fixed_fla_triton():
        return
    from triton import knobs
    from triton.backends.musa import compiler

    original = compiler.MUSABackend.parse_options
    if getattr(original, "_tileops_sdk", False):
        return
    prefix = Path(compiler._DEFAULT_MUSA_PREFIX) / "bin"
    llc, lld = prefix / "llc", prefix / "ld.lld"
    if not (llc.is_file() and lld.is_file()):
        return
    if compiler._detect_llvm_major_version(str(llc)) != 14:
        return

    @wraps(original)
    def parse_options(self, opts):
        explicit = (
            opts.get("llc_path")
            or opts.get("lld_path")
            or knobs.musa.llc_path
            or knobs.musa.lld_path
        )
        if compiler._capability_from_arch(self.target.arch) in (31, 32) and not explicit:
            opts = {**opts, "llc_path": str(llc), "lld_path": str(lld)}
        return original(self, opts)

    parse_options._tileops_sdk = True
    compiler.MUSABackend.parse_options = parse_options
