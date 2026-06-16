"""Face enrollment and recognition built on the `face_recognition` library.

`face_recognition` (which wraps dlib's ResNet model) is imported lazily so the
rest of the app can load and report a friendly message if it isn't installed.
"""

import numpy as np

import db

DEFAULT_TOLERANCE = 0.5  # lower = stricter match


def _fr():
    """Lazily import face_recognition with a clear error if missing."""
    try:
        import face_recognition
        return face_recognition
    except ImportError as e:  # pragma: no cover - environment dependent
        raise ImportError(
            "The 'face_recognition' package (and dlib) is required for face "
            "detection. Install it with: pip install face_recognition"
        ) from e


def encode_faces(image: np.ndarray):
    """Return (encodings, boxes) for all faces found in an RGB image."""
    fr = _fr()
    boxes = fr.face_locations(image)
    encodings = fr.face_encodings(image, boxes)
    return encodings, boxes


def enroll(name: str, image: np.ndarray) -> str:
    """Enroll the single largest face in the image under `name`.

    Only the embedding is stored; the image itself is discarded.
    """
    name = name.strip()
    if not name:
        raise ValueError("Name is required for enrollment.")

    encodings, boxes = encode_faces(image)
    if not encodings:
        raise ValueError("No face detected. Try a clearer, front-facing image.")

    # Pick the largest face by bounding-box area.
    idx = int(np.argmax([(b[2] - b[0]) * (b[1] - b[3]) for b in boxes]))
    db.add_encoding(name, encodings[idx])
    return f"Enrolled {name}."


def recognize(image: np.ndarray, tolerance: float = DEFAULT_TOLERANCE, log: bool = True):
    """Recognize all faces in an image against the enrolled set.

    Returns a list of dicts: {name, box, distance, logged}.
    """
    fr = _fr()
    known_names, known_encodings = db.flat_known()
    encodings, boxes = encode_faces(image)

    results = []
    for enc, box in zip(encodings, boxes):
        name, distance, logged = "Unknown", None, False
        if known_encodings:
            distances = fr.face_distance(known_encodings, enc)
            best = int(np.argmin(distances))
            if distances[best] <= tolerance:
                name = known_names[best]
                distance = float(distances[best])
                if log:
                    logged = db.log_attendance(name)
        results.append({"name": name, "box": box, "distance": distance, "logged": logged})
    return results
