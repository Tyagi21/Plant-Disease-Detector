import streamlit as st
import os
import shutil
from utils import predict_image

# Set up Streamlit app title
st.set_page_config(page_title="Plant Disease Detector", layout="centered")
st.title("🌿 Plant Disease Detection App")
st.write("Upload an image of a plant leaf to detect its disease.")

# Folder to temporarily save uploaded images
UPLOAD_FOLDER = "sample_inputs"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# File uploader
uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Save uploaded file
    uploaded_file_path = os.path.join(UPLOAD_FOLDER, uploaded_file.name)
    with open(uploaded_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Show the uploaded image
    st.image(uploaded_file, caption="Uploaded Leaf Image", use_container_width=True)

    # Predict disease
    with st.spinner("🔍 Analyzing..."):
        result, confidence = predict_image(uploaded_file_path)

    st.success(f"✅ Prediction: **{result}**")
    st.info(f"🔬 Confidence: **{confidence * 100:.2f}%**")

    # Cleanup the uploaded image after prediction
    try:
        os.remove(uploaded_file_path)
    except Exception as e:
        st.warning(f"Could not delete file: {e}")
