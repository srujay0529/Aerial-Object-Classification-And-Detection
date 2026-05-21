import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
import time

# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="Aerial Object Classification",
    page_icon="🛸",
    layout="centered"
)

# -----------------------------------
# Theme State
# -----------------------------------

if "theme" not in st.session_state:
    st.session_state.theme = "dark"

# -----------------------------------
# Shared compact sidebar CSS (always applied)
# -----------------------------------

st.markdown("""
<style>
[data-testid="stSidebar"] {
    min-width: 200px !important;
    max-width: 215px !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] td,
[data-testid="stSidebar"] th {
    font-size: 0.76rem !important;
    line-height: 1.3 !important;
    margin: 0 !important;
    padding: 1px 0 !important;
}
[data-testid="stSidebar"] h2 {
    font-size: 0.93rem !important;
    margin: 5px 0 1px 0 !important;
}
[data-testid="stSidebar"] h3 {
    font-size: 0.80rem !important;
    margin: 5px 0 1px 0 !important;
}
[data-testid="stSidebar"] hr {
    margin: 4px 0 !important;
}
[data-testid="stSidebar"] table {
    font-size: 0.72rem !important;
    margin: 2px 0 !important;
    width: 100% !important;
}
[data-testid="stSidebar"] ul,
[data-testid="stSidebar"] ol {
    margin: 0 !important;
    padding-left: 13px !important;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------
# Theme CSS
# -----------------------------------

if st.session_state.theme == "dark":
    st.markdown("""
    <style>
        .stApp { background-color: #0e1117; color: #fafafa; }
        .main-title { color: #7ecfff; text-align: center; font-size: 2.4rem; font-weight: 800; margin-bottom: 0.2rem; }
        .subtitle { text-align: center; color: #aab4c4; font-size: 1rem; margin-bottom: 1.5rem; }
        .prediction-box { background: linear-gradient(135deg, #0d2a45, #0a1929); border: 2px solid #1e90ff; border-radius: 14px; padding: 22px 28px; margin-top: 18px; box-shadow: 0 4px 24px rgba(30,144,255,0.18); }
        .prediction-label { font-size: 1.5rem; font-weight: 700; color: #1e90ff; margin-bottom: 6px; }
        .confidence-msg { font-size: 1rem; margin-top: 8px; color: #ffd700; }
        .status-predicting { color: #1e90ff; font-weight: 600; font-size: 1.05rem; }
        .status-done { color: #00d084; font-weight: 600; font-size: 1.05rem; }
        .footer { color: #556; text-align: center; font-size: 0.85rem; margin-top: 2rem; }
    </style>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
    <style>
        /* ===== Light Theme Base ===== */
        .stApp { background-color: #f0f4ff !important; color: #1a1a2e !important; }
        .block-container { background-color: #f0f4ff !important; }

        /* ===== File Uploader Wrapper ===== */
        [data-testid="stFileUploader"] {
            background-color: #ffffff !important;
            border: 2px dashed #1e90ff !important;
            border-radius: 12px !important;
        }

        /* ===== Inner drop zone ===== */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #ffffff !important;
            border-radius: 10px !important;
        }

        /* ===== All child divs/sections inside uploader ===== */
        [data-testid="stFileUploader"] div,
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploader"] label,
        [data-testid="stFileUploaderDropzone"] > div {
            background-color: #ffffff !important;
            color: #1a1a2e !important;
        }

        /* ===== Text inside uploader ===== */
        [data-testid="stFileUploader"] span,
        [data-testid="stFileUploader"] p,
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] p,
        [data-testid="stFileUploaderDropzone"] small {
            color: #333333 !important;
        }

        /* ===== Upload cloud icon — WHITE fill on blue bg fix ===== */
        /* Override the SVG to show as outline/stroke style, not filled blue */
        [data-testid="stFileUploaderDropzone"] svg {
            fill: none !important;
            stroke: #1e90ff !important;
            stroke-width: 1.5px !important;
            color: #1e90ff !important;
        }
        [data-testid="stFileUploaderDropzone"] svg path {
            fill: none !important;
            stroke: #1e90ff !important;
        }
        [data-testid="stFileUploaderDropzone"] svg circle {
            fill: none !important;
            stroke: #1e90ff !important;
        }
        [data-testid="stFileUploaderDropzone"] svg rect {
            fill: none !important;
            stroke: #1e90ff !important;
        }
        [data-testid="stFileUploaderDropzone"] svg polyline,
        [data-testid="stFileUploaderDropzone"] svg line {
            fill: none !important;
            stroke: #1e90ff !important;
        }

        /* ===== Browse files button ===== */
        [data-testid="stFileUploader"] button,
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #1e90ff !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 700 !important;
            box-shadow: 0 2px 8px rgba(30,144,255,0.3) !important;
        }
        [data-testid="stFileUploader"] button:hover,
        [data-testid="stFileUploaderDropzone"] button:hover {
            background-color: #1565c0 !important;
        }

        /* ===== Rest of light theme ===== */
        .main-title { color: #1565c0; text-align: center; font-size: 2.4rem; font-weight: 800; margin-bottom: 0.2rem; }
        .subtitle { text-align: center; color: #5c6880; font-size: 1rem; margin-bottom: 1.5rem; }
        .prediction-box { background: linear-gradient(135deg, #e8f4ff, #f0f8ff); border: 2px solid #1e90ff; border-radius: 14px; padding: 22px 28px; margin-top: 18px; box-shadow: 0 4px 24px rgba(30,144,255,0.12); }
        .prediction-label { font-size: 1.5rem; font-weight: 700; color: #1565c0; margin-bottom: 6px; }
        .confidence-msg { font-size: 1rem; margin-top: 8px; color: #b8860b; }
        .status-predicting { color: #1e90ff; font-weight: 600; font-size: 1.05rem; }
        .status-done { color: #00a86b; font-weight: 600; font-size: 1.05rem; }
        .footer { color: #9aa; text-align: center; font-size: 0.85rem; margin-top: 2rem; }
    </style>
    """, unsafe_allow_html=True)

# -----------------------------------
# Sidebar
# -----------------------------------

with st.sidebar:

    # 🎨 Theme — top
    st.markdown("### 🎨 Theme")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("☀️ Light"):
            st.session_state.theme = "light"
            st.rerun()
    with col2:
        if st.button("🌙 Dark"):
            st.session_state.theme = "dark"
            st.rerun()
    current_theme = "🌙 Dark" if st.session_state.theme == "dark" else "☀️ Light"
    st.caption(f"Current: **{current_theme}**")

    st.markdown("---")

    # All headings restored, compact layout
    st.markdown(
        """
## 🛸 About the App
**Aerial Object Classification** uses a deep learning model to identify objects in aerial images.

---
### 🐦 Bird vs 🚁 Drone
Upload any aerial image — the model predicts whether it's a **Bird** or a **Drone**.

---
### 📌 How to Use
1. Upload `.jpg` / `.jpeg` / `.png`
2. Click **Predict**
3. View result & confidence score

---
### 🔥 Confidence Levels
| Score | Level |
|-------|-------|
| ≥ 95% | 🔥 Extremely High |
| ≥ 80% | 💪 High |
| ≥ 60% | 🙂 Moderate |
| < 60% | 🤔 Low |

---
### ⚙️ Tech Stack
- **Streamlit** — UI Framework
- **TensorFlow/Keras** — Deep Learning
- **PIL / NumPy** — Image Processing
        """
    )

# -----------------------------------
# Load Model
# -----------------------------------

@st.cache_resource
def load_trained_model():
    return load_model("models/best_model.h5")

model = load_trained_model()

# -----------------------------------
# App Title
# -----------------------------------

st.markdown('<div class="main-title">🛸 Aerial Object Classification</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload an aerial image to detect whether it contains a 🐦 Bird or a 🚁 Drone</div>', unsafe_allow_html=True)

# -----------------------------------
# Prediction Functions
# -----------------------------------

def predict_image(image):
    image = image.resize((224, 224))
    image = np.array(image)
    image = image / 255.0
    image = np.expand_dims(image, axis=0)
    prediction = model.predict(image)
    predicted_class = np.argmax(prediction)
    confidence = float(np.max(prediction))
    class_names = ["Bird", "Drone"]
    return class_names[predicted_class], confidence

def get_confidence_message(confidence):
    if confidence >= 0.95:
        return "🔥 Extremely High Confidence — The model is very certain!"
    elif confidence >= 0.80:
        return "💪 High Confidence — Strong prediction!"
    elif confidence >= 0.60:
        return "🙂 Moderate Confidence — Reasonably sure."
    else:
        return "🤔 Low Confidence — Result may be uncertain."

# -----------------------------------
# File Upload
# -----------------------------------

uploaded_file = st.file_uploader(
    "📁 Upload an Aerial Image",
    type=["jpg", "jpeg", "png"]
)

# -----------------------------------
# Display & Predict
# -----------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    st.image(image, caption="📷 Uploaded Image", use_container_width=True)

    if st.button("🔍 Predict"):

        status_placeholder = st.empty()
        status_placeholder.markdown(
            '<p class="status-predicting">🔵 Predicting.... Please wait...</p>',
            unsafe_allow_html=True
        )

        progress_bar = st.progress(0)
        for pct in range(0, 80, 10):
            time.sleep(0.07)
            progress_bar.progress(pct)

        predicted_label, confidence = predict_image(image)

        for pct in range(80, 101, 5):
            time.sleep(0.04)
            progress_bar.progress(pct)

        status_placeholder.markdown(
            '<p class="status-done">✅ Prediction Completed!</p>',
            unsafe_allow_html=True
        )

        class_emoji = "🐦" if predicted_label == "Bird" else "🚁"
        confidence_msg = get_confidence_message(confidence)
        confidence_pct = int(confidence * 100)

        st.markdown(
            f"""
            <div class="prediction-box">
                <div class="prediction-label">
                    {class_emoji} Prediction: <span style="color:#1e90ff">{predicted_label}</span>
                </div>
                <div style="margin-top:10px; font-size:0.97rem;">
                    <b>Confidence Score:</b> {confidence:.4f} &nbsp; ({confidence_pct}%)
                </div>
                <div class="confidence-msg">{confidence_msg}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("#### 📊 Confidence Level")
        bar_color = (
            "#00d084" if confidence >= 0.80
            else "#ffd700" if confidence >= 0.60
            else "#ff4b4b"
        )
        st.markdown(
            f"""
            <div style="background:#dde;border-radius:8px;height:22px;width:100%;margin-top:4px;">
                <div style="
                    background:{bar_color};
                    width:{confidence_pct}%;
                    height:22px;
                    border-radius:8px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    color:#fff;
                    font-weight:700;
                    font-size:0.85rem;
                ">
                    {confidence_pct}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

# -----------------------------------
# Footer
# -----------------------------------

st.markdown("---")
st.markdown(
    '<div class="footer">Developed using Streamlit · TensorFlow · Deep Learning 🚀</div>',
    unsafe_allow_html=True
)