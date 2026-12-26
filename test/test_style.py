"""The rules of the code layout, read from the syntax tree."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "photosieve"
FILES = sorted(p for p in SRC.rglob("*.py") if p.name != "__init__.py")
CELLS = [
    "Description",
    "Imports",
    "Globals",
    "Classes",
    "Private helpers",
    "Public functions",
]
LAYERS = [
    {"photos", "store"},
    {"features", "groups", "grades"},
    {"main", "config", "people"},
    {"cli"},
]
KINDS = ["features", "groups", "grades"]
PURE = [p for p in FILES if p.parent.name in KINDS]

every_file = pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)


def _tree(path):
    return ast.parse(path.read_text())


def _functions(path):
    return [n for n in _tree(path).body if isinstance(n, ast.FunctionDef)]


def _layer(module):
    return next(i for i, names in enumerate(LAYERS) if module in names)


def _imports(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.ImportFrom):
            yield node.module
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


@every_file
def test_cells_stand_in_order(path):
    lines = path.read_text().splitlines()
    cells = [line[5:] for line in lines if line.startswith("# %% ")]
    assert cells == [c for c in CELLS if c in cells]
    assert cells[:2] == CELLS[:2]


@every_file
def test_imports_go_down(path):
    here = path.parent.name if path.parent.name in KINDS else path.stem
    for name in _imports(path):
        parts = name.split(".")
        if parts[0] == "photosieve":
            assert _layer(parts[1]) < _layer(here) or parts[1] == here
        assert name != "sqlite3" or here in {"store", "main"}


@pytest.mark.parametrize("path", PURE, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_a_module_is_named_after_its_function(path):
    public = [f.name for f in _functions(path) if not f.name.startswith("_")]
    assert path.stem in public
    calls = {
        n.func.id
        for n in ast.walk(_tree(path))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    methods = {n.attr for n in ast.walk(_tree(path)) if isinstance(n, ast.Attribute)}
    assert not calls & {"print", "open"}
    assert not methods & {"open", "read_text", "write_text"}


@pytest.mark.parametrize("path", [p for p in PURE if p.parent.name == "features"])
def test_a_feature_follows_the_template(path):
    names = [
        t.id
        for n in _tree(path).body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    ]
    assert names[:2] == ["VERSION", "INPUTS"]
    assert "load" in [f.name for f in _functions(path)]


@every_file
def test_classes_hold_data_only(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.ClassDef):
            assert [b.id for b in node.bases] == ["NamedTuple"]
            assert not any(isinstance(n, ast.FunctionDef) for n in node.body)
