import streamlit as st
import joblib
import pandas as pd
import sys

sys.path.insert(0, "src")
from clean_text import clean_text

# Page configuration
st.set_page_config(
    page_title="AI Emotion Detection",
    page_icon="😊",
    layout="wide"
)

# Load trained model and vectorizer
@st.cache_resource
def load_models():
    model = joblib.load("models/svm_model.pkl")
    vectorizer = joblib.load(
        "models/tfidf_vectorizer.pkl"
    )
    return model, vectorizer

model, vectorizer = load_models()

# Emotion labels
emotions = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

# Emotion emojis
emojis = {
    "Sadness": "😢",
    "Joy": "😊",
    "Love": "❤️",
    "Anger": "😠",
    "Fear": "😨",
    "Surprise": "😲"
}

# Prediction function
def predict_emotion(text):
    cleaned = clean_text(text)

    if not cleaned:
        return "Unknown"

    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]

    return emotions[prediction]


# Website heading
st.title("😊 AI Emotion Detection")

st.write(
    "AI-powered emotion detection for social "
    "media posts using NLP and Machine Learning."
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a feature",
    [
        "Single Emotion Detection",
        "Bulk CSV Prediction"
    ]
)

# Single prediction
if page == "Single Emotion Detection":

    st.header("Single Emotion Detection")

    user_text = st.text_area(
        "Enter your social media post:",
        height=150
    )

    if st.button("Detect Emotion"):

        if user_text.strip():

            emotion = predict_emotion(user_text)

            if emotion == "Unknown":
                st.warning("Please enter meaningful text.")
            else:
                st.success(
                    f"Detected Emotion: "
                    f"{emojis[emotion]} {emotion}"
                )

        else:
            st.warning("Please enter some text.")


# Bulk CSV prediction
elif page == "Bulk CSV Prediction":

    st.header("Bulk CSV Emotion Prediction")

    st.write("Upload a CSV file containing a 'text' column.")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            if "text" not in df.columns:
                st.error("CSV must contain a 'text' column.")

            elif df.empty:
                st.warning("The CSV file is empty.")

            else:
                st.subheader("Uploaded Dataset")
                st.dataframe(df.head())

                if st.button("Predict All Emotions"):

                    df["predicted_emotion"] = (
                        df["text"]
                        .fillna("")
                        .astype(str)
                        .apply(predict_emotion)
                    )

                    st.subheader("Prediction Results")
                    st.dataframe(df)

                    st.subheader("Emotion Distribution")

                    counts = (
                        df["predicted_emotion"]
                        .value_counts()
                    )

                    st.bar_chart(counts)

                    st.metric(
                        "Total Posts",
                        len(df)
                    )

                    csv = df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Results",
                        data=csv,
                        file_name="emotion_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:
            st.error(f"Error reading CSV: {e}")

st.divider()

st.caption(
    "Model: Linear SVM | Test Accuracy: 88.30%"
)