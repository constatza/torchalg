"""``_rust.pyi`` describes the compiled extension: the same public names and signatures."""

from __future__ import annotations

import ast
import inspect
from importlib.resources import files

import pytest

from torchalg import _rust

type Members = dict[str, ast.FunctionDef | ast.ClassDef | ast.AnnAssign]


def _public(name: str) -> bool:
    return not name.startswith("_")


def _named(body: list[ast.stmt]) -> Members:
    members: Members = {}
    for node in body:
        match node:
            case ast.FunctionDef(name=name) | ast.ClassDef(name=name) if _public(name):
                members[name] = node
            case ast.AnnAssign(target=ast.Name(id=name)) if _public(name):
                members[name] = node
    return members


def _stub_parameters(function: ast.FunctionDef) -> list[str]:
    names = [a.arg for a in (*function.args.posonlyargs, *function.args.args)]
    return [n for n in names if n != "self"]


def _runtime_parameters(function: object) -> list[str]:
    return [n for n in inspect.signature(function).parameters if n != "self"]  # ty: ignore[invalid-argument-type]


@pytest.fixture(scope="module")
def stub() -> Members:
    """The public top-level definitions of ``_rust.pyi``."""
    source = files("torchalg").joinpath("_rust.pyi").read_text(encoding="utf-8")
    return _named(ast.parse(source).body)


def test_stub_lists_every_public_name(stub: Members) -> None:
    assert set(stub) == {n for n in dir(_rust) if _public(n)}


def test_stub_functions_match_their_signatures(stub: Members) -> None:
    for name, node in stub.items():
        if isinstance(node, ast.FunctionDef):
            assert _stub_parameters(node) == _runtime_parameters(getattr(_rust, name)), name


def test_stub_classes_match_their_members(stub: Members) -> None:
    for name, node in stub.items():
        cls = getattr(_rust, name)
        if not isinstance(node, ast.ClassDef) or issubclass(cls, BaseException):
            continue
        members = _named(node.body)
        assert set(members) == {n for n in dir(cls) if _public(n)}, name
        for member, definition in members.items():
            if isinstance(definition, ast.FunctionDef):
                runtime = _runtime_parameters(getattr(cls, member))
                assert _stub_parameters(definition) == runtime, f"{name}.{member}"
