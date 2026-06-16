"""Smart Attendance Monitor — Streamlit demo UI.

Run with:  streamlit run src/app.py

Workflow: Enroll a face → Take attendance (recognize) → View/Export/Email report.
Works with either a webcam (st.camera_input) or an uploaded image.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import db
import recognizer

load_dotenv()

st.set_page_config(page_title="Smart Attendance Monitor", page_icon="🎓", layout="centered")
st.title("🎓 Smart Attendance Monitor")
st.caption("Face-recognition attendance demo. Stores only face embeddings — never raw images.")


def _to_rgb_array(uploaded) -> np.ndarray:
    """Convert a Streamlit image (camera or upload) to an RGB numpy array."""
    from PIL import Image
    img = Image.open(uploaded).convert("RGB")
    return np.array(img)


def _image_input(key: str):
    """Offer webcam first, with an upload fallback. Returns a file-like or None."""
    mode = st.radio("Image source", ["Webcam", "Upload"], horizontal=True, key=f"mode_{key}")
    if mode == "Webcam":
        return st.camera_input("Capture", key=f"cam_{key}")
    return st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"], key=f"up_{key}")


tab_enroll, tab_attend, tab_report = st.tabs(["➕ Enroll", "📸 Take Attendance", "📊 Report"])

# --- Enroll ---------------------------------------------------------------
with tab_enroll:
    st.subheader("Enroll a new person")
    name = st.text_input("Name")
    img = _image_input("enroll")
    if st.button("Enroll", type="primary", disabled=not (name and img)):
        try:
            msg = recognizer.enroll(name, _to_rgb_array(img))
            st.success(msg + " (raw image discarded)")
        except Exception as e:
            st.error(str(e))

    names = db.enrolled_names()
    st.write(f"**Enrolled ({len(names)}):** " + (", ".join(names) if names else "none yet"))

# --- Take attendance ------------------------------------------------------
with tab_attend:
    st.subheader("Recognize & log attendance")
    tol = st.slider("Match strictness (lower = stricter)", 0.3, 0.7,
                    recognizer.DEFAULT_TOLERANCE, 0.05)
    img = _image_input("attend")
    if st.button("Recognize", type="primary", disabled=not img):
        try:
            results = recognizer.recognize(_to_rgb_array(img), tolerance=tol)
            if not results:
                st.warning("No faces detected.")
            for r in results:
                if r["name"] == "Unknown":
                    st.error("Unknown face")
                else:
                    extra = "logged ✅" if r["logged"] else "already logged today"
                    st.success(f"{r['name']} ({extra}) — distance {r['distance']:.3f}")
        except Exception as e:
            st.error(str(e))

# --- Report ---------------------------------------------------------------
with tab_report:
    st.subheader("Attendance report")
    if db.ATTENDANCE_FILE.exists():
        df = pd.read_csv(db.ATTENDANCE_FILE)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download CSV", df.to_csv(index=False),
                           file_name="attendance.csv", mime="text/csv")

        with st.expander("Email this report"):
            to = st.text_input("Recipient email")
            if st.button("Send email", disabled=not to):
                try:
                    import emailer
                    st.success(emailer.send_report(to, str(db.ATTENDANCE_FILE)))
                except Exception as e:
                    st.error(str(e))
    else:
        st.info("No attendance recorded yet.")
