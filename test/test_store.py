"""The store: values come back as they went in, and only for their key."""

import numpy as np
import pandas as pd

from photosieve.store import current, open_store, write


def test_values_come_back(tmp_path):
    con = open_store(tmp_path / "s.sqlite")
    vector = np.array([0.5, 1.5], np.float32)
    write(con, [("a", 1, "k", vector), ("b", 1, "k", [[0.1, 0.2], None])])
    write(con, [("c", 1, "k", -5), ("d", 1, "k", None)])
    keys = pd.Series({1: "k"})
    assert (current(con, "a", keys)[1] == vector).all()
    assert current(con, "b", keys)[1] == [[0.1, 0.2], None]
    assert current(con, "c", keys)[1] == -5
    assert current(con, "d", keys).empty


def test_another_key_is_out_of_date(tmp_path):
    con = open_store(tmp_path / "s.sqlite")
    write(con, [("a", 1, "old", 1.0), ("a", 2, "new", 2.0)])
    assert current(con, "a", pd.Series({1: "new", 2: "new"})).to_dict() == {2: 2.0}
