# %% Description
"""Config: the limits and weights of the package, with those of a file on top."""

# %% Imports
from pathlib import Path

import yaml

from photosieve.grades import GRADES

# %% Globals
DEFAULTS = Path(__file__).with_name("config.yaml")
WEIGHTED = {"weights": {}, "within": None}
WITHIN = (None, "place", "trip", "motif", "scene")


# %% Private helpers
def _on_top(entries: dict, name: str, options: dict) -> dict:
    if name not in entries or set(options) - set(entries[name]):
        raise ValueError(f"config: unknown name in {name}: {options}")
    return {**entries, name: {**entries[name], **options}}


def _merged(config: dict, own: dict) -> dict:
    if unknown := set(own) - set(config):
        raise ValueError(f"config: unknown sections {unknown}")
    names = {**config["weighted"], **own.get("weighted", {})}
    grades = {name: config["weighted"].get(name, {}) for name in names}
    config["weighted"] = {name: {**WEIGHTED, **spec} for name, spec in grades.items()}
    for section, entries in own.items():
        for name, options in entries.items():
            config[section] = _on_top(config[section], name, options)
    return config


def _ordered(weighted: dict[str, dict]) -> dict[str, dict]:
    ready, waiting = {}, dict(weighted)
    while waiting:
        known = {*GRADES, "taste", *ready}
        found = {n: s for n, s in waiting.items() if set(s["weights"]) <= known}
        if not found:
            raise ValueError(f"config: unknown grades in the weights of {[*waiting]}")
        ready |= found
        waiting = {n: s for n, s in waiting.items() if n not in found}
    return ready


# %% Public functions
def read_config(path: Path | None) -> dict:
    """Return the config of the package, with the options of a file on top.

    The file names only the options that differ. The weighted grades come back
    in an order in which each one follows the grades that it reads. An unknown
    name is an error.
    """
    config = yaml.safe_load(DEFAULTS.read_text())
    config = _merged(config, (yaml.safe_load(path.read_text()) if path else None) or {})
    if taken := {*GRADES, "taste"} & set(config["weighted"]):
        raise ValueError(f"config: a measured grade has the name {taken}")
    if wrong := [s for s in config["weighted"].values() if s["within"] not in WITHIN]:
        raise ValueError(f"config: unknown group in {wrong}")
    return {**config, "weighted": _ordered(config["weighted"])}
