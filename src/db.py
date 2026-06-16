"""Persistence layer for face embeddings and attendance logs.

Privacy by design: we store only 128-dimensional face *embeddings*, never the
raw enrollment images. This mirrors the biometric template protection approach
described in the project report.
"""

import os
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.getenv("ATTENDANCE_DATA_DIR", "data"))
EMB_FILE = DATA_DIR / "embeddings.pkl"
ATTENDANCE_FILE = DATA_DIR / "attendance.csv"


def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_embeddings() -> dict:
    """Return {name: [encoding, ...]}."""
    if not EMB_FILE.exists():
        return {}
    with open(EMB_FILE, "rb") as f:
        return pickle.load(f)


def save_embeddings(embeddings: dict) -> None:
    _ensure_data_dir()
    with open(EMB_FILE, "wb") as f:
        pickle.dump(embeddings, f)


def add_encoding(name: str, encoding: np.ndarray) -> None:
    """Add one face encoding for a person (raw image is never stored)."""
    embeddings = load_embeddings()
    embeddings.setdefault(name, []).append(np.asarray(encoding))
    save_embeddings(embeddings)


def enrolled_names() -> list:
    return sorted(load_embeddings().keys())


def flat_known() -> tuple:
    """Flatten embeddings into (names, encodings) parallel lists for matching."""
    names, encodings = [], []
    for name, encs in load_embeddings().items():
        for e in encs:
            names.append(name)
            encodings.append(np.asarray(e))
    return names, encodings


def log_attendance(name: str) -> bool:
    """Append a (date, time, name) row. Skips duplicates for the same person
    on the same day. Returns True if a new row was written."""
    _ensure_data_dir()
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")

    if _already_logged(name, today):
        return False

    write_header = not ATTENDANCE_FILE.exists()
    with open(ATTENDANCE_FILE, "a", encoding="utf-8") as f:
        if write_header:
            f.write("date,time,name\n")
        f.write(f"{today},{now.strftime('%H:%M:%S')},{name}\n")
    return True


def _already_logged(name: str, day: str) -> bool:
    if not ATTENDANCE_FILE.exists():
        return False
    with open(ATTENDANCE_FILE, encoding="utf-8") as f:
        next(f, None)  # skip header
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 3 and parts[0] == day and parts[2] == name:
                return True
    return False
