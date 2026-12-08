"""Collect pytest case-to-operator mappings into a JSON file."""

import argparse
import ast
import concurrent.futures
import dis
import functools
import importlib.abc
import importlib.machinery
import importlib.metadata
import inspect
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path.home() / ".tileops" / "collect.json"
CASE_DIRS = {"test": Path("tests/ops"), "bench": Path("benchmarks/ops")}
_COMPILE_ALIASES = None
_COLLECTED_CASES = []
_DYNAMIC_EVENTS = []


def _install_virtual_modules(arch):
    def record(name):
        return None

    class DType:
        def __init__(self, name):
            self.name = name

        @property
        def is_complex(self):
            return self.name.startswith("complex")

        def __repr__(self):
            return "torch." + self.name

        __str__ = __repr__

    class TensorMeta(type):
        def __getattr__(cls, name):
            record("torch.Tensor." + name)
            return MagicMock(name="torch.Tensor." + name)

    class Device:
        def __init__(self, name, index=None):
            if isinstance(name, Device):
                self.type, self.index = name.type, name.index
            else:
                parts = name.split(":", 1)
                self.type = parts[0]
                self.index = int(parts[1]) if len(parts) > 1 else index

        def __str__(self):
            return self.type if self.index is None else f"{self.type}:{self.index}"

        __repr__ = __str__

    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.__spec__ = importlib.machinery.ModuleSpec("torch", loader=None, is_package=True)
    torch.__version__ = importlib.metadata.version("torch")
    torch.dtype = DType
    torch.Tensor = TensorMeta("Tensor", (), {})
    torch.device = Device
    autograd = types.ModuleType("torch.autograd")
    autograd.__path__ = []
    autograd.Function = type(
        "Function", (), {"apply": classmethod(lambda cls, *args, **kwargs: None)}
    )
    torch.autograd = autograd
    sys.modules["torch.autograd"] = autograd

    def compiler_disable(function=None, **kwargs):
        if function is None:
            return lambda decorated: decorated
        return function

    torch.compiler = types.SimpleNamespace(disable=compiler_disable)
    torch.accelerator = types.SimpleNamespace(
        current_accelerator=lambda **kwargs: Device("musa"), current_device_index=lambda: arch[2]
    )
    torch.musa = types.SimpleNamespace(
        is_available=lambda: True,
        Stream=type("Stream", (), {}),
        current_device=lambda: arch[2],
        device_count=lambda: arch[3],
        get_device_properties=lambda device: types.SimpleNamespace(major=arch[0], minor=arch[1]),
    )
    for name in (
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
        "float4_e2m1fn_x2",
        "complex64",
        "complex128",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "bool",
    ):
        setattr(torch, name, DType(name))
    for name, target in (
        ("half", "float16"),
        ("float", "float32"),
        ("double", "float64"),
        ("short", "int16"),
        ("int", "int32"),
        ("long", "int64"),
    ):
        setattr(torch, name, getattr(torch, target))

    def missing(name):
        if name.startswith("__"):
            raise AttributeError(name)
        record("torch." + name)
        value = MagicMock(name="torch." + name)
        value.__name__ = name
        setattr(torch, name, value)
        return value

    torch.__getattr__ = missing
    sys.modules["torch"] = torch

    class StubModule(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            record(self.__name__ + "." + name)
            value = (
                type(name, (), {})
                if name in ("FakeTensor", "FakeTensorMode", "AutoTuneImpl", "AutoTuner")
                else MagicMock(name=self.__name__ + "." + name)
            )
            setattr(self, name, value)
            return value

    class StubImporter(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith("torch.") or fullname.split(".", 1)[0] in ("tilelang", "tvm"):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec):
            return StubModule(spec.name)

        def exec_module(self, module):
            module.__path__ = []

    sys.meta_path.insert(0, StubImporter())


def _install_lazy_causal_indices():
    from tileops.manifest import _workload

    generator = _workload.GENERATORS["causal_topk_indices"]
    within = _workload._within
    in_range = _workload.PREDICATES["in_range"]

    class LazyCausalIndices:
        def __init__(self, rng, batch, length, kv_heads, topk, extent, q_start, stride):
            self.rng = rng
            self.arguments = (batch, length, kv_heads, topk, extent, q_start, stride)
            self.extent = extent
            self._values = None

        def materialize(self):
            if self._values is None:
                self._values = generator(self.rng, *self.arguments)
            return self._values

        def __iter__(self):
            return iter(self.materialize())

        def __len__(self):
            return len(self.materialize())

        def __getitem__(self, index):
            return self.materialize()[index]

    def lazy_generator(rng, batch, length, kv_heads, topk, extent, q_start, stride):
        if min(batch, length, kv_heads, topk, extent, stride) <= 0 or q_start < 0:
            raise ValueError(
                "causal_topk_indices needs positive B, S, H_kv, K, E, stride and start >= 0"
            )
        return LazyCausalIndices(rng, batch, length, kv_heads, topk, extent, q_start, stride)

    def lazy_within(values, bound):
        if isinstance(values, LazyCausalIndices):
            if 0 <= values.extent < bound:
                return True
            values = values.materialize()
        return within(values, bound)

    def lazy_in_range(values, low, high):
        if isinstance(values, LazyCausalIndices):
            if low <= 0 and values.extent < high:
                return True
            values = values.materialize()
        return in_range(values, low, high)

    _workload.GENERATORS["causal_topk_indices"] = lazy_generator
    _workload._within = lazy_within
    _workload.PREDICATES["in_range"] = lazy_in_range


def _virtual_pytest():
    _install_virtual_modules(json.loads(os.environ["TILEOPS_VIRTUAL_ARCH"]))
    _install_lazy_causal_indices()
    raise SystemExit(pytest.main(sys.argv[1:]))


if os.environ.get("TILEOPS_FAST_COLLECT") == "1" and "--collect-only" in sys.argv:
    _entry_points = importlib.metadata.entry_points

    def _collect_entry_points(*args, **kwargs):
        if kwargs.get("group") == "tileops.backends":
            return ()
        return _entry_points(*args, **kwargs)

    importlib.metadata.entry_points = _collect_entry_points


def _compile_aliases():
    global _COMPILE_ALIASES
    if _COMPILE_ALIASES is not None:
        return _COMPILE_ALIASES
    path = ROOT / "tests" / "ops" / "test_compile_boundary.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        _COMPILE_ALIASES = {}
        return _COMPILE_ALIASES
    functions = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        functions[node.name] = {
            call.func.id
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id.endswith("Op")
        }
    aliases = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Tuple, ast.List)) or len(node.elts) < 2:
            continue
        slug, function = node.elts[:2]
        if isinstance(function, ast.Call):
            function = function.func
        if (
            isinstance(slug, ast.Constant)
            and isinstance(slug.value, str)
            and isinstance(function, ast.Name)
        ):
            ops = functions.get(function.id, set())
            if ops:
                aliases[slug.value] = ops
    _COMPILE_ALIASES = aliases
    return aliases


sys.path.insert(0, str(ROOT / "src"))


@pytest.hookimpl(trylast=True)
def pytest_runtest_logreport(report):
    if not os.environ.get("TILEOPS_COLLECT_DYNAMIC") or report.when not in ("setup", "call"):
        return
    operators = []
    for key, value in getattr(report, "user_properties", []):
        if key == "op" and value:
            operators.append(value)
        elif key == "ops" and value:
            operators.extend(part for part in value.split(",") if part)
    if not operators:
        return
    _DYNAMIC_EVENTS.extend(
        {"case_id": report.nodeid, "operator": operator} for operator in dict.fromkeys(operators)
    )


def _param_names(value, names, depth=0):
    if depth > 3:
        return set()
    if isinstance(value, str):
        return ({value, value.rsplit(".", 1)[-1]}) & names
    if isinstance(value, type):
        return {value.__name__} & names
    if isinstance(value, functools.partial):
        return _param_names((value.func, value.args, value.keywords), names, depth + 1)
    if inspect.isfunction(value):
        captured = []
        for cell in value.__closure__ or ():
            try:
                captured.append(cell.cell_contents)
            except ValueError:
                continue
        captured.extend(value.__defaults__ or ())
        captured.extend((value.__kwdefaults__ or {}).values())
        found = set().union(*(_param_names(part, names, depth + 1) for part in captured))
        if value.__name__ == "<lambda>" and not any(
            "JUMP" in instruction.opname or instruction.opname == "FOR_ITER"
            for instruction in dis.get_instructions(value)
        ):
            found.update(
                name
                for name in value.__code__.co_names
                if name in names
                and isinstance(value.__globals__.get(name), type)
                and value.__globals__[name].__name__ == name
            )
        return found
    call = getattr(value, "_call", None)
    name = getattr(getattr(call, "signature", None), "name", None)
    if isinstance(name, str) and name in names:
        return {name}
    if isinstance(value, (tuple, list, set, frozenset)):
        return set().union(*(_param_names(part, names, depth + 1) for part in value))
    if isinstance(value, dict):
        return set().union(*(_param_names(part, names, depth + 1) for part in value.values()))
    values = getattr(value, "__dict__", {})
    if isinstance(values, dict):
        return set().union(*(_param_names(part, names, depth + 1) for part in values.values()))
    return set()


@functools.cache
def _body_operators(function, names):
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        definition = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        body = ast.Module(body=definition.body, type_ignores=[])
        return frozenset(
            candidate
            for node in ast.walk(body)
            if (
                candidate := (
                    node.id
                    if isinstance(node, ast.Name)
                    else node.attr
                    if isinstance(node, ast.Attribute)
                    else node.value
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)
                    else None
                )
            )
            in names
        )
    except (OSError, TypeError, SyntaxError, IndentationError, StopIteration):
        return frozenset()


def _specialized_body_operators(function, names, params):
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        definition = next(
            node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
    except (OSError, TypeError, SyntaxError, IndentationError, StopIteration):
        return None
    unknown = object()

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, bool, type(None))):
            return node.value
        if isinstance(node, ast.Name):
            result = params.get(node.id, unknown)
            return result if type(result) in (str, int, bool, type(None)) else unknown
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            result = value(node.operand)
            return unknown if result is unknown else not result
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = value(node.left), value(node.comparators[0])
            if left is unknown or right is unknown:
                return unknown
            if isinstance(node.ops[0], ast.Eq):
                return left == right
            if isinstance(node.ops[0], ast.NotEq):
                return left != right
        return unknown

    class Specialize(ast.NodeTransformer):
        def visit_If(self, node):
            condition = value(node.test)
            node = self.generic_visit(node)
            if condition is unknown:
                return node
            return node.body if condition else node.orelse

        def visit_IfExp(self, node):
            condition = value(node.test)
            if condition is unknown:
                return self.generic_visit(node)
            return self.visit(node.body if condition else node.orelse)

    body = ast.Module(body=definition.body, type_ignores=[])
    body = Specialize().visit(body)
    return {
        candidate
        for node in ast.walk(body)
        if (
            candidate := (
                node.id
                if isinstance(node, ast.Name)
                else node.attr
                if isinstance(node, ast.Attribute)
                else node.value
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
                else None
            )
        )
        in names
    }


def _bound_helper_operators(function, names, params, owner=None):
    unknown = object()
    found = set()

    class LocalFunction:
        def __init__(self, current, definition, bindings):
            self.current = current
            self.definition = definition
            self.bindings = bindings.copy()

    def scan(current, bindings, depth, definition=None):
        if depth > 5:
            return unknown
        if definition is None:
            try:
                if current.__name__ == "<lambda>":
                    source_path = inspect.getsourcefile(current)
                    tree = ast.parse(Path(source_path).read_text(encoding="utf-8"))
                    candidates = [
                        node
                        for node in ast.walk(tree)
                        if isinstance(node, ast.Lambda)
                        and node.lineno == current.__code__.co_firstlineno
                    ]
                    if len(candidates) != 1:
                        return unknown
                    definition = candidates[0]
                else:
                    tree = ast.parse(textwrap.dedent(inspect.getsource(current)))
                    definition = next(
                        node
                        for node in tree.body
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    )
            except (OSError, TypeError, SyntaxError, IndentationError, StopIteration):
                return unknown

        def resolve(node):
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                return bindings.get(node.id, current.__globals__.get(node.id, unknown))
            if isinstance(node, (ast.List, ast.Tuple)):
                return tuple(resolve(part) for part in node.elts)
            if isinstance(node, ast.Starred):
                return resolve(node.value)
            if isinstance(node, ast.Attribute):
                base = resolve(node.value)
                if base is itertools and node.attr == "product":
                    return itertools.product
                if node.attr == "is_complex" and type(base) is getattr(
                    sys.modules.get("torch"), "dtype", None
                ):
                    return getattr(base, node.attr, unknown)
                return unknown
            if isinstance(node, ast.GeneratorExp) and len(node.generators) == 1:
                generator = node.generators[0]
                values = resolve(generator.iter)
                if (
                    isinstance(generator.target, ast.Name)
                    and not generator.ifs
                    and isinstance(values, tuple)
                    and len(values) <= 16
                ):
                    previous = bindings.get(generator.target.id, unknown)
                    for value in values:
                        bindings[generator.target.id] = value
                        resolve(node.elt)
                    bindings[generator.target.id] = previous
                return unknown
            if isinstance(node, ast.Dict):
                for part in node.values:
                    resolve(part)
                return unknown
            if isinstance(node, ast.Compare):
                resolve(node.left)
                for part in node.comparators:
                    resolve(part)
                return unknown
            if isinstance(node, ast.IfExp):
                condition = resolve(node.test)
                if type(condition) is bool:
                    return resolve(node.body if condition else node.orelse)
                return unknown
            if isinstance(node, ast.Subscript):
                mapping, key = resolve(node.value), resolve(node.slice)
                if type(mapping) is dict and type(key) in (str, int, bool):
                    return mapping.get(key, unknown)
                return unknown
            if isinstance(node, ast.Call):
                target = resolve(node.func)
                arguments = [resolve(part) for part in node.args]
                keywords = {
                    part.arg: resolve(part.value) for part in node.keywords if part.arg is not None
                }
                if (
                    target is itertools.product
                    and not node.keywords
                    and not any(isinstance(part, ast.Starred) for part in node.args)
                    and all(type(part) in (tuple, dict) for part in arguments)
                ):
                    values = tuple(itertools.islice(itertools.product(*arguments), 17))
                    return values if len(values) <= 16 else unknown
                if (
                    owner is not None
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "self"
                ):
                    target = inspect.getattr_static(owner, node.func.attr, unknown)
                    arguments.insert(0, unknown)
                if isinstance(node.func, ast.Name) and node.func.id in names:
                    found.add(node.func.id)
                elif isinstance(target, type) and target.__name__ in names:
                    found.add(target.__name__)
                elif isinstance(target, LocalFunction):
                    local_bindings = target.bindings.copy()
                    for parameter, argument in zip(
                        target.definition.args.args, arguments, strict=False
                    ):
                        local_bindings[parameter.arg] = argument
                    local_bindings.update(keywords)
                    return scan(target.current, local_bindings, depth + 1, target.definition)
                elif (
                    inspect.isfunction(target)
                    and target.__module__ == "workloads.workload_base"
                    and target.__name__ == "manifest_call"
                    and arguments
                    and isinstance(arguments[0], str)
                    and arguments[0] in names
                ):
                    found.add(arguments[0])
                elif inspect.isfunction(target) and target.__module__ == function.__module__:
                    try:
                        bound = inspect.signature(target).bind_partial(*arguments, **keywords)
                    except TypeError:
                        return unknown
                    bound.apply_defaults()
                    return scan(target, dict(bound.arguments), depth + 1)
            return unknown

        def statements(nodes):
            def bind(target, value):
                if isinstance(target, ast.Name):
                    bindings[target.id] = value
                elif (
                    isinstance(target, (ast.List, ast.Tuple))
                    and isinstance(value, tuple)
                    and len(target.elts) == len(value)
                ):
                    for part, item in zip(target.elts, value, strict=True):
                        bind(part, item)

            for node in nodes:
                if isinstance(node, ast.Return):
                    return resolve(node.value) if node.value else unknown
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    result = resolve(node.value) if node.value else unknown
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        bind(target, result)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    bindings[node.name] = LocalFunction(current, node, bindings)
                elif isinstance(node, ast.Expr):
                    resolve(node.value)
                elif isinstance(node, ast.Assert):
                    resolve(node.test)
                elif isinstance(node, ast.For):
                    values = resolve(node.iter)
                    if (isinstance(values, tuple) or type(values) is dict) and len(values) <= 16:
                        for item in values:
                            bind(node.target, item)
                            statements(node.body)
                elif isinstance(node, ast.If):
                    condition = resolve(node.test)
                    if type(condition) is bool:
                        result = statements(node.body if condition else node.orelse)
                        if result is not unknown:
                            return result
                elif isinstance(node, (ast.Try, ast.With)):
                    result = statements(node.body)
                    if result is not unknown:
                        return result
            return unknown

        if isinstance(definition, ast.Lambda):
            return resolve(definition.body)
        return statements(definition.body)

    scan(function, dict(params), 0)
    return found


def _kernel_operators(function, names):
    module = function.__globals__
    kernels = {
        value
        for name in function.__code__.co_names
        if isinstance((value := module.get(name)), type)
    }
    found = set()
    for name in names:
        operator = module.get(name)
        if not isinstance(operator, type) or operator.__name__ != name:
            continue
        kernel_types = inspect.getattr_static(operator, "kernel_types", None)
        if isinstance(kernel_types, dict) and any(
            kernel in kernels for kernel in kernel_types.values() if isinstance(kernel, type)
        ):
            found.add(name)
    return found


@functools.lru_cache(maxsize=1)
def _operator_dependencies():
    dependencies = {}
    source_root = ROOT / "src"
    for path in (source_root / "tileops").rglob("*.py"):
        if not any(part in {"_ops", "_kernels"} for part in path.parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeError):
            continue
        module = ".".join(path.relative_to(source_root).with_suffix("").parts)
        if module.endswith(".__init__"):
            module = module.removesuffix(".__init__")
        imports = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                for alias in node.names:
                    imports[alias.asname or alias.name] = (node.module, alias.name)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for part in ast.walk(node):
                if isinstance(part, ast.Name) and part.id in imports:
                    dependencies.setdefault(imports[part.id], set()).add((module, node.name))
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id not in imports:
                    dependencies.setdefault((module, base.id), set()).add((module, node.name))
    return dependencies


def _dependency_operators(function, names):
    referenced = {
        (value.__module__, value.__name__)
        for name in function.__code__.co_names
        if isinstance((value := function.__globals__.get(name)), type)
        and value.__module__.startswith("tileops._ops.")
    }
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError, IndentationError):
        tree = None
    if tree is not None:
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                for alias in node.names:
                    if (alias.asname or alias.name) in called:
                        referenced.add((node.module, alias.name))
    dependencies = _operator_dependencies() if referenced else {}
    visited = set(referenced)
    pending = list(referenced)
    while pending:
        for dependent in dependencies.get(pending.pop(), ()):
            if dependent not in visited:
                visited.add(dependent)
                pending.append(dependent)
    return {name for _, name in visited if name in names}


@functools.cache
def _workload_registry():
    from workloads.calls import _load

    result = []
    for name, factory in _load().items():
        if isinstance(factory, functools.partial):
            factory = factory.func
        cls = factory if isinstance(factory, type) else inspect.signature(factory).return_annotation
        if isinstance(cls, type):
            result.append((name, cls))
    return result


def _workload_operators(function, names):
    referenced = {
        function.__globals__[name]
        for name in function.__code__.co_names
        if name in function.__globals__
        and (
            inspect.isfunction(function.__globals__[name])
            or isinstance(function.__globals__[name], type)
        )
    }
    workloads = [value for value in referenced if value.__module__.startswith("workloads.")]
    if not workloads:
        return set()
    found = set()
    for name, cls in _workload_registry():
        if name not in names:
            continue
        if any(isinstance(value, type) and issubclass(cls, value) for value in workloads):
            found.add(name)
            continue
        reference = getattr(cls, "ref_program", None)
        if inspect.isfunction(reference) and any(
            reference.__globals__.get(identifier) in workloads
            for identifier in reference.__code__.co_names
        ):
            found.add(name)
    return found


@functools.cache
def _helper_operator_candidates(function, names):
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError, IndentationError):
        return frozenset()
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        target = function.__globals__.get(node.func.id)
        if inspect.isfunction(target) and target.__module__ == function.__module__:
            found.update(_body_operators(target, names))
    return frozenset(found)


def _operators(item, names):
    markers = list(item.iter_markers(name="op"))
    if markers:
        return {
            arg for marker in markers for arg in marker.args if isinstance(arg, str)
        } & names, "declared"
    if list(item.iter_markers(name="infra")):
        return set(), "infra"
    params = getattr(getattr(item, "callspec", None), "params", {})
    found = _param_names(params, names)
    if found:
        source = "param"
        if (
            item.nodeid.startswith("tests/ops/")
            and _helper_operator_candidates(item.function, frozenset(names)) - found
        ):
            additional = _bound_helper_operators(item.function, names, params, item.cls) - found
            if additional:
                found.update(additional)
                source = "param+bound_helper"
        return found, source
    aliases_allowed = item.nodeid.startswith("tests/ops/test_compile_boundary.py::")
    for value in re.findall(r"\[([^]]+)\]", item.nodeid) if aliases_allowed else ():
        slug = value.split(",", 1)[0]
        aliases = _compile_aliases().get(slug)
        if aliases:
            found = aliases & names
            if len(found) == 1:
                return found, "case_alias"
            if found:
                return set(), "unresolved"
    found = _body_operators(item.function, frozenset(names))
    if found:
        if len(found) > 1 and params:
            specialized = _specialized_body_operators(item.function, names, params)
            if specialized:
                found = specialized
        source = "body"
        if _helper_operator_candidates(item.function, frozenset(names)) - found:
            additional = _bound_helper_operators(item.function, names, params, item.cls) - found
            if additional:
                found = set(found) | additional
                source = "body+bound_helper"
        return found, source
    found = _bound_helper_operators(item.function, names, params, item.cls)
    if found:
        return found, "bound_helper"
    found = _kernel_operators(item.function, names)
    if found:
        return found, "kernel_types"
    for marker in item.iter_markers(name="packaging"):
        family = marker.kwargs.get("family")
        if isinstance(family, str):
            from tileops.manifest import load_manifest

            found = {name for name, entry in load_manifest().items() if entry["family"] == family}
            if found:
                return found & names, "family"
    found = _workload_operators(item.function, names)
    if found:
        return found, "workload_registry"
    found = _dependency_operators(item.function, names)
    return (found, "operator_dependency") if found else (set(), "unresolved")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    if os.environ.get("TILEOPS_COLLECT_OUTPUT"):
        names = set(json.loads(os.environ["TILEOPS_COLLECT_NAMES_JSON"]))
        _COLLECTED_CASES[:] = [
            {"case_id": item.nodeid, "operators": sorted(operators), "source": source}
            for item in items
            for operators, source in [_operators(item, names)]
        ]
    selection = os.environ.get("TILEOPS_COLLECT_SELECTION")
    if selection:
        selected = set(json.loads(selection))
        deselected = [item for item in items if item.nodeid not in selected]
        items[:] = [item for item in items if item.nodeid in selected]
        config.hook.pytest_deselected(items=deselected)


def pytest_sessionfinish(session, exitstatus):
    if os.environ.get("TILEOPS_COLLECT_OUTPUT"):
        print("TILEOPS_COLLECT_RESULT=" + json.dumps(_COLLECTED_CASES), flush=True)
    if os.environ.get("TILEOPS_COLLECT_DYNAMIC"):
        print("TILEOPS_COLLECT_DYNAMIC_RESULT=" + json.dumps(_DYNAMIC_EVENTS), flush=True)


def collect_dynamic(cases, env):
    candidates = [case for case in cases if case["source"] == "unresolved"]
    files = sorted(
        {case["case_id"].split("::", 1)[0] for case in candidates if case["source"] != "infra"}
    )
    if not candidates:
        return {}, []
    env = env.copy()
    env.pop("TILEOPS_COLLECT_OUTPUT", None)
    env["TILEOPS_COLLECT_ONLY"] = "1"
    env["TILEOPS_COLLECT_DYNAMIC"] = "1"
    env["TILEOPS_COLLECT_SELECTION"] = json.dumps([case["case_id"] for case in candidates])
    print(
        f"discovering runtime operators: {len(candidates)} ambiguous cases in one process",
        flush=True,
    )
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "musa_dev.build_site.collect",
        "--tileops-target=detect",
        "--tileops-device=musa",
        f"--rootdir={ROOT}",
        *files,
    ]
    incomplete = []
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        incomplete.append({"file_count": len(files), "reason": "timeout after 120s"})
    except KeyboardInterrupt:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise
    else:
        if process.returncode != 0:
            incomplete.append(
                {"file_count": len(files), "reason": f"pytest exit {process.returncode}"}
            )
    observed = {}
    marker = "TILEOPS_COLLECT_DYNAMIC_RESULT="
    for line in output.splitlines():
        if not line.startswith(marker):
            continue
        for event in json.loads(line[len(marker) :]):
            observed.setdefault(event["case_id"], set()).add(event["operator"])
    return observed, incomplete


def collect_batch(kind, index, paths, env):
    child_env = env.copy()
    child_env["TILEOPS_COLLECT_OUTPUT"] = "1"
    if child_env.get("TILEOPS_VIRTUAL_ARCH"):
        entrypoint = [
            sys.executable,
            "-c",
            "from musa_dev.build_site.collect import _virtual_pytest; _virtual_pytest()",
        ]
    else:
        entrypoint = [sys.executable, "-m", "pytest"]
    command = [
        *entrypoint,
        "--collect-only",
        "-q",
        "-p",
        "musa_dev.build_site.collect",
        "--tileops-target=detect",
        "--tileops-device=musa",
        f"--rootdir={ROOT}",
        *(str(path) for path in paths),
    ]
    try:
        completed = subprocess.run(
            command, cwd=ROOT, env=child_env, capture_output=True, text=True, timeout=1800
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{kind} batch {index} timed out: {paths}") from exc
    marker = "TILEOPS_COLLECT_RESULT="
    collected = (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED)
    if child_env.get("TILEOPS_VIRTUAL_ARCH") and (
        completed.returncode not in collected or marker not in completed.stdout
    ):
        child_env.pop("TILEOPS_VIRTUAL_ARCH", None)
        command[: len(entrypoint)] = [sys.executable, "-m", "pytest"]
        print(f"{kind} batch {index}: virtual collection failed, retrying real imports", flush=True)
        try:
            completed = subprocess.run(
                command, cwd=ROOT, env=child_env, capture_output=True, text=True, timeout=1800
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{kind} batch {index} fallback timed out: {paths}") from exc
    if completed.returncode not in collected or marker not in completed.stdout:
        details = completed.stderr.strip() or "\n".join(
            line for line in completed.stdout.splitlines() if not line.startswith(marker)
        )
        raise RuntimeError(
            f"{kind} batch {index} failed (exit {completed.returncode}): {paths}\n{details[-8000:]}"
        )
    line = next(line for line in completed.stdout.splitlines() if line.startswith(marker))
    return json.loads(line[len(marker) :])


def collect_parallel(kind, files, env, workers):
    if not files:
        raise RuntimeError(f"no {kind} files found in {CASE_DIRS[kind]}")
    batches = [[] for _ in range(min(workers, len(files)))]
    for index, file in enumerate(files):
        batches[index % len(batches)].append(file)
    cases = []
    print(f"collecting {kind}: {len(files)} files, {len(batches)} workers", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(batches)) as pool:
        futures = {
            pool.submit(collect_batch, kind, index, batch, env): index
            for index, batch in enumerate(batches)
        }
        for future in concurrent.futures.as_completed(futures):
            index = futures[future]
            batch_cases = future.result()
            cases.extend(batch_cases)
            print(f"{kind} batch {index}: {len(batch_cases)} cases", flush=True)
    by_id = {}
    for case in cases:
        case_id = case["case_id"]
        if case_id in by_id:
            raise RuntimeError(f"duplicate {kind} case: {case_id}")
        by_id[case_id] = case
    return [by_id[case_id] for case_id in sorted(by_id)]


def case_file(nodeid):
    return nodeid.split("::", 1)[0]


def incremental_files(paths, attribution):
    selected = {kind: set() for kind in CASE_DIRS}
    known = {kind: {case_file(nodeid) for nodeid in cases} for kind, cases in attribution.items()}
    for path in paths:
        path = (ROOT / path).resolve()
        kind = next(
            (
                kind
                for kind, directory in CASE_DIRS.items()
                if path.is_relative_to(ROOT / directory)
            ),
            None,
        )
        if kind is None:
            raise ValueError(f"case file must be under tests/ops or benchmarks/ops: {path}")
        if path.suffix != ".py" or not path.name.startswith(("test_", "bench_")):
            raise ValueError(f"not a test or benchmark file: {path}")
        relative = path.relative_to(ROOT).as_posix()
        if not path.is_file() and (path.exists() or relative not in known[kind]):
            raise ValueError(f"case file not found in the checkout or existing mapping: {relative}")
        selected[kind].add(relative)
    return selected


def index_cases(operators, attribution):
    result = {
        "ops": {name: {kind: [] for kind in CASE_DIRS} for name in operators},
        "unresolved": {kind: [] for kind in CASE_DIRS},
        "attribution": attribution,
    }
    for kind, cases in attribution.items():
        for nodeid, case in sorted(cases.items()):
            if not case["operators"] and case["source"] != "infra":
                result["unresolved"][kind].append(nodeid)
            for operator in case["operators"]:
                result["ops"][operator][kind].append(nodeid)
    return result


def main():
    from tileops.manifest import load_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, nargs="?", default=DEFAULT_OUTPUT, help="output JSON path"
    )
    parser.add_argument(
        "--files", type=Path, nargs="+", help="refresh only these test or benchmark files"
    )
    parser.add_argument("--workers", type=int, default=8, help="parallel collection workers")
    parser.add_argument("--real", action="store_true", help="use real framework imports")
    parser.add_argument(
        "--dynamic", action="store_true", help="attempt runtime discovery for unresolved tests"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    operators = sorted(load_manifest())
    attribution = {kind: {} for kind in CASE_DIRS}
    selected = None
    affected = set()
    if args.files:
        try:
            previous = json.loads(args.output.read_text(encoding="utf-8"))
            if set(previous["ops"]) != set(operators):
                raise ValueError("the operator list changed; run a full collect first")
            attribution = {kind: previous["attribution"][kind] for kind in CASE_DIRS}
            selected = incremental_files(args.files, attribution)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"cannot refresh {args.output}: {exc}")
    env = os.environ.copy()
    if env.pop("PYTEST_ADDOPTS", None):
        print("ignoring PYTEST_ADDOPTS to collect all cases", file=sys.stderr, flush=True)
    for name in (
        "TILEOPS_COLLECT_ONLY",
        "TILEOPS_COLLECT_OUTPUT",
        "TILEOPS_COLLECT_DYNAMIC",
        "TILEOPS_COLLECT_SELECTION",
        "TILEOPS_VIRTUAL_ARCH",
    ):
        env.pop(name, None)
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    env["TILEOPS_TARGET"] = "musa"
    env["TILEOPS_BACKEND"] = "musa"
    if args.real:
        env.pop("TILEOPS_FAST_COLLECT", None)
    if not args.real:
        try:
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import json, torch; "
                    "device = torch.accelerator.current_accelerator(check_available=True); "
                    "assert device is not None and device.type == 'musa'; "
                    "properties = torch.musa.get_device_properties("
                    "torch.accelerator.current_device_index()); "
                    "print(json.dumps([properties.major, properties.minor, "
                    "torch.accelerator.current_device_index(), torch.musa.device_count()]))",
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            print("MUSA device probe timed out", file=sys.stderr)
            return 1
        if probe.returncode != 0:
            print(f"MUSA device probe failed:\n{probe.stderr}", file=sys.stderr)
            return 1
        try:
            env["TILEOPS_VIRTUAL_ARCH"] = json.dumps(json.loads(probe.stdout.splitlines()[-1]))
        except (IndexError, ValueError) as exc:
            print(f"invalid MUSA device probe result: {exc}", file=sys.stderr)
            return 1
        env["TILEOPS_FAST_COLLECT"] = "1"
    env["TILEOPS_COLLECT_NAMES_JSON"] = json.dumps(operators)
    for kind, directory in CASE_DIRS.items():
        if selected is None:
            files = sorted(
                path
                for path in (ROOT / directory).rglob("*.py")
                if path.name.startswith(("test_", "bench_"))
            )
        else:
            if not selected[kind]:
                continue
            files = sorted(ROOT / path for path in selected[kind] if (ROOT / path).is_file())
            for nodeid, info in list(attribution[kind].items()):
                if case_file(nodeid) in selected[kind]:
                    affected.update(info["operators"])
                    del attribution[kind][nodeid]
        try:
            cases = (
                collect_parallel(kind, files, env, args.workers)
                if files or selected is None
                else []
            )
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if kind == "test" and args.dynamic:
            observed, _ = collect_dynamic(cases, env)
            for case in cases:
                dynamic = observed.get(case["case_id"], set()) & set(operators)
                if dynamic and case["source"] not in ("declared", "infra"):
                    case["operators"] = sorted(dynamic)
                    case["source"] = "dynamic"
        for case in cases:
            attribution[kind][case["case_id"]] = {
                "operators": case["operators"],
                "source": case["source"],
            }
            if selected is not None:
                affected.update(case["operators"])
    result = index_cases(operators, attribution)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as stage:
        path = Path(stage) / args.output.name
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        path.replace(args.output)
    print(
        f"case mapping: {args.output}; unresolved test={len(result['unresolved']['test'])}, bench={len(result['unresolved']['bench'])}"
    )
    if selected is not None:
        print(f"affected operators: {','.join(sorted(affected)) or '(none)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
