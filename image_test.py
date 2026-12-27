import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Image Analysis", page_icon="📷")

st.title("📷 Image Emotion Analysis")
st.write("Upload a clear face image to detect faces.")

uploaded = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    img = np.array(image)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = detector.detectMultiScale(gray, 1.1, 5)

    for x, y, w, h in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 3)

    st.image(img, caption="Face Detection Result")
    st.success(f"Faces detected: {len(faces)}")
