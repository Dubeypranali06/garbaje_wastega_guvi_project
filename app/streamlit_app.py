
import os, json, io
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="WasteVision ♻️", page_icon="♻️", layout="centered")

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "best_model.keras")
CLASSES_PATH = os.path.join(ARTIFACTS_DIR, "class_names.json")

st.title("WasteVision ♻️")
st.caption("Deep Learning Waste Classifier — Upload an image to get the predicted category and confidence.")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("Model not found. Train the model first to create artifacts/best_model.keras")
        st.stop()
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

@st.cache_resource
def load_class_names():
    if not os.path.exists(CLASSES_PATH):
        st.error("Class names not found. Train the model to generate artifacts/class_names.json")
        st.stop()
    with open(CLASSES_PATH, "r") as f:
        return json.load(f)

model = load_model()
class_names = load_class_names()

uploaded = st.file_uploader("Upload a waste image (jpg/png/webp)", type=["jpg","jpeg","png","webp"])
topk = st.slider("Show Top‑K predictions", min_value=1, max_value=min(5, len(class_names)), value=3)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    # Model contains its own resizing/preprocess layers; just add a batch dim
    arr = np.asarray(image, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)

    with st.spinner("Running inference..."):
        probs = model.predict(arr, verbose=0)[0]
        idxs = np.argsort(probs)[::-1][:topk]
        preds = [(class_names[i], float(probs[i])) for i in idxs]

    st.subheader("Prediction")
    best_label, best_conf = preds[0]
    st.metric(best_label, f"{best_conf*100:.1f}%")

    with st.expander("Top‑K details"):
        for lbl, p in preds:
            st.write(f"- **{lbl}** — {p*100:.2f}%")
