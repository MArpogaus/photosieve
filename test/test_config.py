"""The config: own options on top of the defaults, and no silent typo."""

import re
from pathlib import Path

import pytest
import yaml

from photosieve.config import read_config
from photosieve.main import rate


@pytest.fixture
def own(tmp_path):
    """Read a config file with the given text."""

    def _own(text):
        path = tmp_path / "own.yaml"
        path.write_text(text)
        return read_config(path)

    return _own


def test_a_file_names_only_what_differs(own):
    config = own("groups: {scene: {gap_s: 60}}\nweighted: {shot: {weights: {eyes: 1}}}")
    assert config["groups"]["scene"] == {"gap_s": 60, "max_hamming": 8, "min_cos": 0.95}
    assert config["weighted"]["shot"] == {"within": "scene", "weights": {"eyes": 1}}
    assert own("") == read_config(None)


def test_an_own_grade_can_enter_another_one(own, photos, store):
    text = "{portrait: {weights: {exposure: 1}}, best: {weights: {portrait: 1}}}"
    table = rate(photos, store, own(f"weighted: {text}"), None)
    assert table["best"].notna().any()
    assert table["best"].equals(table["portrait"].rename("best"))


@pytest.mark.parametrize(
    "text",
    [
        "weights: {}\ngroup: {scene: {gap_s: 1}}",
        "groups: {scen: {gap_s: 1}}",
        "groups: {scene: {gap: 1}}",
        "weighted: {best: {weights: {smyle: 1}}}",
        "weighted: {best: {weights: {best: 1}}}",
        "weighted: {shot: {within: scen}}",
        "weighted: {smile: {weights: {eyes: 1}}}",
    ],
)
def test_a_typo_is_an_error(own, text):
    with pytest.raises(ValueError, match="config: "):
        own(text)


def _options(block, name=""):
    for key, value in block.items():
        if isinstance(value, dict):
            yield from _options(value, f"{name}{key}.")
        else:
            yield f"{name}{key}", str(value)


def test_the_design_names_each_default():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "src" / "photosieve" / "config.yaml").read_text())
    del config["features"]
    text = (root / "docs" / "design.md").read_text()
    rows = re.findall(r"^\| `(\w+\.[\w.]+)` +\| (\S+) +\|$", text, re.MULTILINE)
    assert rows == list(_options(config))
