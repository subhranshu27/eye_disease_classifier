from huggingface_hub import hf_hub_download
import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf

# ---------- Page config ----------
st.set_page_config(
    page_title="Eye Disease Classifier",
    page_icon="👁️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------- Custom CSS ----------
st.markdown("""
<style>
    .main {
        background-color: #0f1116;
    }
    .title-container {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
    }
    .title-container h1 {
        font-size: 2.2rem;
        font-weight: 700;
        color: #e6e6e6;
        margin-bottom: 0.2rem;
    }
    .title-container p {
        color: #9aa0a6;
        font-size: 1rem;
    }
    .stFileUploader {
        border: 2px dashed #3d4451;
        border-radius: 12px;
        padding: 1rem;
    }
    div.stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #4f8cff, #6f6fff);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 0;
        font-size: 1.05rem;
        font-weight: 600;
        transition: 0.2s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(79, 140, 255, 0.35);
    }
    .result-card {
        background-color: #1a1d24;
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        margin-top: 1rem;
        border: 1px solid #2a2f3a;
    }
    .result-label {
        font-size: 1.6rem;
        font-weight: 700;
        color: #4f8cff;
    }
    .result-confidence {
        font-size: 1rem;
        color: #9aa0a6;
        margin-top: 0.3rem;
    }
    .prob-bar-label {
        font-size: 0.85rem;
        color: #c8ccd2;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown("""
<div class="title-container">
    <h1>👁️ Eye Disease Classifier</h1>
    <p>Upload a retinal OCT image to detect CNV, DME, DRUSEN, or Normal</p>
</div>
""", unsafe_allow_html=True)

# ---------- Model loading ----------
MODEL_INPUT_SIZE = (128, 128)  # must match training
class_names = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

@st.cache_resource(show_spinner=False)
def load_model():
    model_path = hf_hub_download(
        repo_id="Muthuswamy/eye_disease-vgg.keras",
        filename="eye_disease_mobnetv3large.keras"
    )
    return tf.keras.models.load_model(model_path)

with st.spinner("Loading model..."):
    model = load_model()

# ---------- Upload ----------
uploaded_file = st.file_uploader(
    "Drag and drop or browse an image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    col1, col2 = st.columns([1, 1])
    image = Image.open(uploaded_file).convert("RGB")

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    # ---------- Preprocess ----------
    img_resized = image.resize(MODEL_INPUT_SIZE)
    img_array = np.array(img_resized, dtype=np.float32) / 255.0   # fix: convert to array + normalize
    img_array = np.expand_dims(img_array, axis=0)

    with col2:
        predict_clicked = st.button("🔍 Analyze Image")

        if predict_clicked:
            with st.spinner("Analyzing..."):
                predictions = model.predict(img_array)[0]
                predicted_idx = np.argmax(predictions)
                predicted_class = class_names[predicted_idx]
                confidence = predictions[predicted_idx] * 100

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">{predicted_class}</div>
                <div class="result-confidence">{confidence:.2f}% confidence</div>
            </div>
            """, unsafe_allow_html=True)

            st.write("")
            st.markdown("**Class probabilities**")
            for name, prob in zip(class_names, predictions):
                st.markdown(f"<div class='prob-bar-label'>{name}</div>", unsafe_allow_html=True)
                st.progress(float(prob))
else:
    st.info("👆 Upload an eye scan image to get started")