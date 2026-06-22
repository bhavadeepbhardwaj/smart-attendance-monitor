"""Tests for enrollment/recognition logic (recognizer.py).

The heavy `face_recognition`/dlib dependency is replaced with a fake module so
these tests run anywhere — they verify our logic (largest-face selection,
match-vs-unknown, attendance logging), not the third-party model.
"""

import types

import numpy as np
import pytest

import recognizer


def _fake_fr(boxes, encodings, distances=None):
    """Build a stand-in for the face_recognition module."""
    fake = types.SimpleNamespace()
    fake.face_locations = lambda image: boxes
    fake.face_encodings = lambda image, b: encodings
    fake.face_distance = lambda known, enc: np.array(distances)
    return fake


IMG = np.zeros((10, 10, 3), dtype=np.uint8)


def test_enroll_picks_largest_face(monkeypatch):
    # boxes are (top, right, bottom, left); second box is larger.
    boxes = [(0, 10, 10, 0), (0, 40, 40, 0)]
    encs = [np.zeros(128), np.ones(128)]
    monkeypatch.setattr(recognizer, "_fr", lambda: _fake_fr(boxes, encs))

    captured = {}
    monkeypatch.setattr(recognizer.db, "add_encoding",
                        lambda name, enc: captured.update(name=name, enc=enc))

    msg = recognizer.enroll("Alice", IMG)
    assert "Alice" in msg
    assert captured["name"] == "Alice"
    assert np.array_equal(captured["enc"], np.ones(128))  # the larger face


def test_enroll_no_face_raises(monkeypatch):
    monkeypatch.setattr(recognizer, "_fr", lambda: _fake_fr([], []))
    with pytest.raises(ValueError):
        recognizer.enroll("Alice", IMG)


def test_enroll_empty_name_raises(monkeypatch):
    with pytest.raises(ValueError):
        recognizer.enroll("   ", IMG)


def test_recognize_matches_and_logs(monkeypatch):
    boxes = [(0, 10, 10, 0)]
    encs = [np.zeros(128)]
    monkeypatch.setattr(recognizer, "_fr",
                        lambda: _fake_fr(boxes, encs, distances=[0.2, 0.9]))
    monkeypatch.setattr(recognizer.db, "flat_known",
                        lambda: (["Alice", "Bob"], [np.zeros(128), np.ones(128)]))
    logged = []
    monkeypatch.setattr(recognizer.db, "log_attendance",
                        lambda name: logged.append(name) or True)

    results = recognizer.recognize(IMG, tolerance=0.5)
    assert len(results) == 1
    assert results[0]["name"] == "Alice"
    assert results[0]["logged"] is True
    assert logged == ["Alice"]


def test_recognize_unknown_when_above_tolerance(monkeypatch):
    boxes = [(0, 10, 10, 0)]
    encs = [np.zeros(128)]
    monkeypatch.setattr(recognizer, "_fr",
                        lambda: _fake_fr(boxes, encs, distances=[0.8, 0.95]))
    monkeypatch.setattr(recognizer.db, "flat_known",
                        lambda: (["Alice", "Bob"], [np.zeros(128), np.ones(128)]))
    monkeypatch.setattr(recognizer.db, "log_attendance", lambda name: True)

    results = recognizer.recognize(IMG, tolerance=0.5)
    assert results[0]["name"] == "Unknown"
    assert results[0]["logged"] is False
