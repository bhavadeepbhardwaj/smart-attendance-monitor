# 🎓 Smart Attendance Monitor

A face-recognition attendance system. Enroll a person from a webcam or photo,
then mark attendance automatically by recognizing faces — logging each person
with a timestamp to a CSV report that can be downloaded or emailed.

**Privacy by design:** the system stores only 128-dimensional face *embeddings*,
never the raw enrollment images. This follows the biometric template protection
approach described in the accompanying project report.

> This repository is the **runnable MVP demo** of a larger academic project.
> The full system design (RTSP IP cameras, passive multi-face recognition at
> scale) is documented in [`docs/`](docs/) and listed under
> [Future improvements](#future-improvements).

---

## Features

- **Enrollment** — register a person from a webcam capture or an uploaded image;
  only the face embedding is kept, the image is discarded.
- **Recognition + logging** — detect and identify faces, mark unknown faces as
  "Unknown", and append `(date, time, name)` to an attendance CSV.
- **Duplicate protection** — a person is logged only once per day.
- **Adjustable strictness** — tune the match tolerance from the UI.
- **Reporting** — view the attendance table, download it as CSV, or email it via
  SMTP over SSL.
- **No-camera fallback** — every step works with uploaded images, so the demo
  runs even on machines without a webcam.

---

## Architecture

```
        Streamlit UI (app.py)
                │
     ┌──────────┼─────────────┐
     ▼          ▼             ▼
  Enroll    Recognize       Report
     │          │             │
     ▼          ▼             ▼
 recognizer.py (face_recognition / dlib ResNet)
     │          │
     ▼          ▼
        db.py  ──▶  data/embeddings.pkl   (face vectors only)
               ──▶  data/attendance.csv   (timestamped log)
                                │
                                ▼
                          emailer.py (SMTP/SSL)
```

- `app.py` — Streamlit UI with Enroll / Take Attendance / Report tabs
- `recognizer.py` — face detection, encoding, enrollment, and matching
- `db.py` — embedding + attendance persistence (privacy-preserving)
- `emailer.py` — emails the CSV report

---

## Technologies used

- Python 3.10+
- [face_recognition](https://github.com/ageitgey/face_recognition) (dlib ResNet-based 128-d embeddings)
- Streamlit — web UI and webcam capture
- NumPy, pandas, Pillow
- smtplib (SMTP over SSL) for report delivery

---

## Project structure

```
smart-attendance/
├── src/
│   ├── app.py          # Streamlit UI
│   ├── recognizer.py   # detection + encoding + matching
│   ├── db.py           # embeddings + attendance store
│   └── emailer.py      # SMTP report sender
├── data/               # generated at runtime (gitignored)
├── docs/               # project report + design docs
├── screenshots/
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

---

## Installation

```bash
git clone <your-repo-url>
cd smart-attendance

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env        # only needed for the email feature
```

**dlib / face_recognition note:** `face_recognition` depends on `dlib`, which
compiles native code. If `pip install face_recognition` fails:

- **macOS:** `brew install cmake` then retry.
- **Ubuntu/Debian:** `sudo apt-get install build-essential cmake` then retry.
- **Conda (easiest):** `conda install -c conda-forge dlib` then
  `pip install face_recognition`.

---

## Usage

```bash
streamlit run src/app.py
```

1. **Enroll** — enter a name, capture/upload a face photo, click *Enroll*.
2. **Take Attendance** — capture/upload a photo, click *Recognize*. Known faces
   are logged; unknown faces are flagged.
3. **Report** — view the log, download the CSV, or email it.

---

## Screenshots

_Add screenshots of each tab to `screenshots/` and reference them here._

---

## Testing

Unit tests cover the persistence layer (`db.py`, using a temp directory) and the
enrollment/recognition logic (`recognizer.py`, with `face_recognition` mocked —
so **no dlib install is needed to run the tests**):

```bash
pytest -q
```

---

## Future improvements (full-system roadmap)

These are described in the project report and are intentionally **out of scope**
for this MVP:

- RTSP IP-camera ingestion to turn existing CCTV into recognition sensors.
- Passive, simultaneous multi-face recognition for whole-classroom capture.
- Anti-spoofing / liveness detection.
- Re-training / fine-tuning the ResNet-34 backbone.
- Scheduled automatic report dispatch to faculty.

---

## License

Released under the [MIT License](LICENSE). For educational use.
