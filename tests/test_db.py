"""Tests for the persistence layer (db.py).

All file paths are redirected to a temp directory so tests never touch real
embedding or attendance data.
"""

import importlib
from pathlib import Path

import numpy as np
import pytest

import db


@pytest.fixture(autouse=True)
def temp_store(tmp_path, monkeypatch):
    """Point db at a fresh temp directory for every test."""
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "EMB_FILE", tmp_path / "embeddings.pkl")
    monkeypatch.setattr(db, "ATTENDANCE_FILE", tmp_path / "attendance.csv")
    yield


def test_add_and_list_encodings():
    db.add_encoding("Alice", np.zeros(128))
    db.add_encoding("Bob", np.ones(128))
    db.add_encoding("Alice", np.full(128, 0.5))  # second sample for Alice
    assert db.enrolled_names() == ["Alice", "Bob"]


def test_flat_known_flattens_all_samples():
    db.add_encoding("Alice", np.zeros(128))
    db.add_encoding("Alice", np.ones(128))
    db.add_encoding("Bob", np.full(128, 0.2))
    names, encs = db.flat_known()
    assert names.count("Alice") == 2
    assert len(encs) == 3


def test_log_attendance_writes_row_and_dedupes():
    assert db.log_attendance("Alice") is True
    assert db.log_attendance("Alice") is False   # duplicate same day
    assert db.log_attendance("Bob") is True

    rows = Path(db.ATTENDANCE_FILE).read_text().strip().splitlines()
    assert rows[0] == "date,time,name"
    names = [r.split(",")[2] for r in rows[1:]]
    assert names == ["Alice", "Bob"]


def test_empty_store_defaults():
    assert db.load_embeddings() == {}
    assert db.enrolled_names() == []
    assert db.flat_known() == ([], [])
