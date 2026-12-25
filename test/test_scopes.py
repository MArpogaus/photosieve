"""Tests of photosieve.scopes: the rules of scopes.yaml and the file of a user."""

import json

import pytest
import yaml
from conftest import REPO

from photosieve import run
from photosieve.scopes import Scope, read_scopes

YEAR = {"name": "year", "by": "year", "min_photos": 1, "share": 30}
TEMPLATE = yaml.safe_load((REPO / "scopes.yaml").read_text())


def _content(*entries):
    return {"scopes": list(entries)}


class TestReadScopes:
    """The scopes of a user are checked before any work."""

    def test_template_parses(self):
        """The template scopes.yaml of the repository holds 4 valid scopes."""
        found = read_scopes(yaml.safe_load((REPO / "scopes.yaml").read_text()))
        assert [s.by for s in found] == ["year", "trip", "place", "people"]

    def test_entry_parses(self):
        """An entry parses into its fields."""
        assert read_scopes(_content(YEAR)) == [Scope("year", "year", 1, 30)]

    def test_long_name_and_large_minimum_parse(self):
        """A name of 32 characters and any minimum of photos pass."""
        entry = {**YEAR, "name": "a" * 32, "min_photos": 10**9}
        assert read_scopes(_content(entry))[0].min_photos == 10**9

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"by": "week"}, "by of scope year must be year, trip, place or"),
            ({"by": None}, "by of scope year must be year, trip, place or"),
            ({"share": 0}, r"share of scope year must be in 1\.\.100"),
            ({"share": 101}, r"share of scope year must be in 1\.\.100"),
            ({"share": True}, r"share of scope year must be in 1\.\.100"),
            ({"share": 2.0}, r"share of scope year must be in 1\.\.100"),
            ({"min_photos": 0}, "min_photos of scope year must be 1 or more"),
            ({"min_photos": True}, "min_photos of scope year must be 1 or more"),
            ({"name": "Year"}, "bad scope name 'Year'"),
            ({"name": "a:b"}, "bad scope name 'a:b'"),
            ({"name": 2024}, "bad scope name 2024"),
            ({"name": "a" * 33}, "name of scope a+ must have at most 32 characters"),
        ],
    )
    def test_bad_entry_fails(self, change, message):
        """Each field is checked: name, by, min_photos and share."""
        with pytest.raises(ValueError, match=message):
            read_scopes(_content({**YEAR, **change}))

    @pytest.mark.parametrize(
        ("entry", "has"),
        [
            ({**YEAR, "extra": 1}, "by, extra, min_photos, name, share"),
            ({"name": "year"}, "name"),
            ("year", "none"),
        ],
    )
    def test_wrong_keys_fail(self, entry, has):
        """An entry needs exactly the 4 keys."""
        with pytest.raises(ValueError, match=f"it has {has}$"):
            read_scopes(_content(entry))

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            (None, "scopes.yaml takes only the keys"),
            ([YEAR], "scopes.yaml takes only the keys"),
            ({"scopes": [YEAR], "x": 1}, "scopes.yaml takes only the keys"),
            ({"scopes": []}, "scopes must be a list of 1 to 50 entries"),
            ({"scopes": YEAR}, "scopes must be a list of 1 to 50 entries"),
            ({"scopes": [YEAR] * 51}, "scopes must be a list of 1 to 50 entries"),
            ({"scopes": [YEAR, YEAR]}, "two scopes have the name 'year'"),
        ],
    )
    def test_bad_file_fails(self, content, message):
        """The file holds one list of 1 to 50 entries with unique names."""
        with pytest.raises(ValueError, match=message):
            read_scopes(content)


GOLDEN = json.loads((REPO / "test" / "golden" / "scopes.json").read_text())


class TestSharedRules:
    """The cases of test/golden/scopes.json; rueckschau checks the same cases."""

    def test_the_template_is_a_case(self):
        """The first case holds the template, so the app knows the defaults."""
        assert GOLDEN[0]["content"] == TEMPLATE

    @pytest.mark.parametrize("case", GOLDEN, ids=lambda case: case["case"])
    def test_case(self, tmp_path, case):
        """A case marked ok passes; each other case fails."""
        (tmp_path / "scopes.yaml").write_text(json.dumps(case["content"]))
        if case["ok"]:
            assert run._scopes(tmp_path, REPO)
        else:
            with pytest.raises(ValueError, match=r"^scopes\.yaml: "):
                run._scopes(tmp_path, REPO)


class TestUserParams:
    """The run reads the file of the user before the targets that use it."""

    def test_missing_file_gives_the_template(self, tmp_path):
        """Without scopes.yaml the user has the template scopes."""
        assert run._scopes(tmp_path, REPO) == read_scopes(TEMPLATE)

    @pytest.mark.parametrize("text", ["", "{}"])
    def test_empty_file_gives_the_template(self, tmp_path, text):
        """A scopes.yaml without a key gives the template scopes."""
        (tmp_path / "scopes.yaml").write_text(text)
        assert run._scopes(tmp_path, REPO) == read_scopes(TEMPLATE)

    def test_own_scopes_replace_the_template(self, tmp_path):
        """The user gets the scopes of the own file only."""
        (tmp_path / "scopes.yaml").write_text(json.dumps(_content(YEAR)))
        assert run._scopes(tmp_path, REPO) == [Scope("year", "year", 1, 30)]

    def test_own_people_keep_the_template_scopes(self, tmp_path):
        """Only the scope people of the template gets the groups of the user."""
        (tmp_path / "scopes.yaml").write_text("people: [[Ada, Bo], [Ada]]")
        found = {s.by: s.people for s in run._scopes(tmp_path, REPO)}
        assert found.pop("people") == (("Ada", "Bo"), ("Ada",))
        assert found == {"year": (), "trip": (), "place": ()}

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("[1]", "scopes.yaml: must hold a mapping"),
            ("scopes: [", "scopes.yaml: while parsing"),
            ("scopes: []", "scopes.yaml: scopes must be a list"),
        ],
    )
    def test_broken_file_fails(self, tmp_path, text, message):
        """A broken file names scopes.yaml in the error."""
        (tmp_path / "scopes.yaml").write_text(text)
        with pytest.raises(ValueError, match=message):
            run._scopes(tmp_path, REPO)
