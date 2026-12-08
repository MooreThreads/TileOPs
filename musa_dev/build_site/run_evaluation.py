"""Check the MUSA evaluation environment and run the complete evaluation workflow."""

import argparse
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
PYTHON_PACKAGES = {
    "pip": "",
    "torch": "2.13.0.post1+musa5.2.0",
    "torch-musa": "2.13.0.post1+musa5.2.0",
    "triton-musa": "3.6.0+musa5.3.0",
    "apache-tvm-ffi": "",
    "torch-c-dlpack-ext": "",
    "mate": "",
    "flashinfer-python": "",
    "flash-mla": "",
    "flash-attn-3": "",
    "flash-kda": "",
    "tilelang-musa": "0.1.16+musa.1",
    "pyyaml": "6.0.1",
    "pytest": "8.4",
    "einops": "",
    "setuptools": None,
    "wheel": "",
    "packaging": "26.0",
    "click": "8.0.0",
    "jinja2": "",
    "requests": "",
    "flash-linear-attention": "0.6.0",
    "fla-core": "0.6.0",
    "transformers": "5.22.2",
    "flag-gems": "5.4.0",
    "tile-kernels": "2.1.0",
    "mamba-ssm": "2.3.2.post1",
    "tileops": "",
}


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def command_version(command, *args, pattern=r"[^\n]*?\b(\d+(?:\.\d+)+)"):
    if not shutil.which(command):
        return None
    result = subprocess.run([command, *args], capture_output=True, text=True)
    match = re.search(pattern, result.stdout + result.stderr) if result.returncode == 0 else None
    return match[1] if match else "unknown"


def library_version(toolkit, library):
    if toolkit is not None:
        path = toolkit / "lib" / f"lib{library}.so"
        if path.is_file():
            match = re.search(r"\.so\.(\d+(?:\.\d+)+)$", path.resolve().name)
            return match[1] if match else "unknown"
    return None


def version_checks():
    compiler = shutil.which("mcc")
    if home := os.environ.get("MUSA_HOME"):
        toolkit = Path(home)
    else:
        toolkit = Path(compiler).parent.parent if compiler else None
    yield "Python", ".".join(map(str, sys.version_info[:3])), "3.12"
    yield "Git", command_version("git", "--version"), ""
    yield "C compiler", command_version("cc", "--version"), ""
    yield "C++ compiler", command_version("c++", "--version"), ""
    yield "CMake", command_version("cmake", "--version"), "3.26.1"
    yield "Ninja", command_version("ninja", "--version"), ""
    yield "MUSA driver", command_version("mthreads-gmi", pattern=r"Driver Version:\s*(\S+)"), ""
    yield (
        "MUSA compiler",
        command_version("mcc", "--version", pattern=r"mcc version\s+(\S+)"),
        "5.3.0",
    )
    yield "MUSA Runtime", library_version(toolkit, "musart"), "5.3.0"
    yield "MUPTI", library_version(toolkit, "mupti"), "1.4.0"
    yield "muDNN", library_version(toolkit, "mudnn"), "3.5.0"
    yield "MCCL", library_version(toolkit, "mccl"), None
    for package, minimum in PYTHON_PACKAGES.items():
        yield package, installed_version(package), minimum


def check_versions(allow_mismatch):
    try:
        from packaging.version import InvalidVersion, Version
    except ImportError:
        print("packaging is required for version checks; see musa_dev/setup.md", file=sys.stderr)
        return False

    blocked = mismatch = False
    for name, actual, minimum in version_checks():
        if minimum is None:
            print(f"INFO     {name}: {actual or 'not found'}", flush=True)
            continue
        if actual is None:
            print(f"MISSING  {name}", flush=True)
            blocked = True
            continue
        try:
            matches = actual != "unknown" and (not minimum or Version(actual) >= Version(minimum))
        except InvalidVersion:
            matches = False
        suffix = f" (requires >= {minimum})" if minimum else ""
        if matches:
            print(f"OK       {name}: {actual}{suffix}", flush=True)
        else:
            print(f"MISMATCH {name}: {actual}{suffix}", flush=True)
            mismatch = True
    for package in ("triton", "flagtree"):
        if actual := installed_version(package):
            print(f"CONFLICT {package}: {actual} (the triton module must come from triton-musa)")
            blocked = True
    if not blocked and mismatch and allow_mismatch:
        print("Proceeding despite version mismatches.", flush=True)
    return not blocked and (not mismatch or allow_mismatch)


def run(script, *args):
    command = [sys.executable, str((SCRIPTS / script).relative_to(ROOT)), *args]
    print(f"\n$ {shlex.join(command)}", flush=True)
    return subprocess.run(command, cwd=ROOT).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", help="comma-separated physical MUSA device indices")
    parser.add_argument("--timeout-per-case", type=float, help="override evaluate.py's case budget")
    parser.add_argument(
        "--versions-only", action="store_true", help="check versions without running evaluation"
    )
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="allow version differences but still reject missing or conflicting packages",
    )
    args = parser.parse_args()
    if not args.versions_only and not args.devices:
        parser.error("--devices is required for full evaluation")
    if args.devices is not None:
        if not re.fullmatch(r"[0-9]+(?:\s*,\s*[0-9]+)*", args.devices):
            parser.error("--devices must be a comma-separated list of non-negative indices")
        devices = list(map(int, args.devices.split(",")))
        if len(devices) != len(set(devices)):
            parser.error("--devices must not contain duplicate indices")
    timeout = args.timeout_per_case
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        parser.error("--timeout-per-case must be positive")

    if not check_versions(args.allow_version_mismatch):
        print("Version check failed; no evaluation results were changed.", file=sys.stderr)
        return 1
    if args.versions_only:
        return 0

    if status := run("collect.py"):
        return status
    options = ["--batch", "--devices", args.devices]
    if timeout is not None:
        options.extend(("--timeout-per-case", str(timeout)))
    status = run("evaluate.py", *options)
    site_status = run("build_site.py")
    return status or site_status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
