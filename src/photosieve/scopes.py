# %% Description
"""Scopes: the rules of ``scopes.yaml``.

A scope is one entry of ``scopes``: a name, a grouping ``by``, a minimum of
photos ``min_photos`` and the ``share`` of its picks. The file may hold a
list ``people`` of groups of names too. The app and the engine read the same
cases (``test/golden/scopes.json``). Each run adds the scope ``LIBRARY``,
which holds all photos; ``scopes.yaml`` cannot name this grouping.
"""

# %% Imports
import re
from dataclasses import dataclass, replace

# %% Globals
FIELDS = ("name", "by", "min_photos", "share")
BYS = ("year", "trip", "place", "people")
MAX_SCOPES = 50
MAX_GROUPS = 100
MAX_NAME = 32
NAME = re.compile(r"[a-z0-9_-]+")
ROLLING = ("people", "library")


# %% Classes
@dataclass(frozen=True)
class Scope:
    """One entry of ``scopes`` in ``scopes.yaml``.

    Attributes
    ----------
    name : str
        Name of the scope, the first part of each result id.
    by : str
        ``year``, ``trip``, ``place``, ``people`` or, for ``LIBRARY`` only,
        ``library``.
    min_photos : int
        Minimum of photos of a part that makes a result.
    share : int
        Picks per result in percent of its motives.
    people : tuple[tuple[str, ...], ...]
        The groups of the user for ``people``, else empty. A group holds the
        names of the people that must all be in a photo.
    """

    name: str
    by: str
    min_photos: int
    share: int
    people: tuple[tuple[str, ...], ...] = ()


LIBRARY = Scope("library", "library", min_photos=1, share=100)


# %% Private helpers
def _entry(entry: object) -> Scope:
    keys = sorted(map(str, entry)) if isinstance(entry, dict) else []
    if keys != sorted(FIELDS):
        name = entry.get("name") if isinstance(entry, dict) else None
        raise ValueError(
            f"scope {name!r} needs exactly the keys {', '.join(FIELDS)}; "
            f"it has {', '.join(keys) or 'none'}"
        )
    name = entry["name"]
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError(f"bad scope name {name!r}")
    if len(name) > MAX_NAME:
        raise ValueError(
            f"name of scope {name} must have at most {MAX_NAME} characters"
        )
    if entry["by"] not in BYS:
        raise ValueError(f"by of scope {name} must be year, trip, place or people")
    minimum = entry["min_photos"]
    if type(minimum) is not int or minimum < 1:
        raise ValueError(f"min_photos of scope {name} must be 1 or more")
    share = entry["share"]
    if type(share) is not int or not 1 <= share <= 100:
        raise ValueError(f"share of scope {name} must be in 1..100")
    return Scope(name, entry["by"], minimum, share)


def _people(block: object) -> tuple[tuple[str, ...], ...]:
    if not isinstance(block, list) or len(block) > MAX_GROUPS:
        raise ValueError(f"people must be a list of at most {MAX_GROUPS} groups")
    for group in block:
        if (
            not isinstance(group, list)
            or not group
            or any(not isinstance(name, str) or not name for name in group)
            or len(set(group)) != len(group)
        ):
            raise ValueError("a group of people must be a list of different names")
    if len({frozenset(group) for group in block}) != len(block):
        raise ValueError("two groups hold the same people")
    return tuple(tuple(group) for group in block)


# %% Public functions
def read_scopes(content: object) -> list[Scope]:
    """Check the content of ``scopes.yaml`` and return its scopes.

    Parameters
    ----------
    content : object
        The parsed YAML: ``scopes`` and the optional ``people``.

    Returns
    -------
    list[Scope]
        The scopes in the order of the file.

    Raises
    ------
    ValueError
        If the content is no mapping of these keys, a list is too long,
        ``scopes`` is empty, an entry is malformed, two entries are equal by
        their name or their people, or no scope takes the people.
    """
    if not isinstance(content, dict) or content.keys() - {"people"} != {"scopes"}:
        raise ValueError("scopes.yaml takes only the keys scopes and people")
    block = content["scopes"]
    if not isinstance(block, list) or not 1 <= len(block) <= MAX_SCOPES:
        raise ValueError(f"scopes must be a list of 1 to {MAX_SCOPES} entries")
    people = _people(content.get("people", []))
    found = [_entry(entry) for entry in block]
    if people and all(scope.by != "people" for scope in found):
        raise ValueError("people needs a scope by people")
    found = [replace(s, people=people) if s.by == "people" else s for s in found]
    names = [scope.name for scope in found]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"two scopes have the name {twice[0]!r}")
    return found
