import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path
from PIL import Image

# ---------------------------------
# PROJECT CONFIGURATION
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BASE_DIR / "src"))

from clean_text import clean_text
from image_ocr import extract_text

st.set_page_config(
    page_title="AI Emotion Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# PROFESSIONAL UI DESIGN
# ---------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #334155;
}

h1, h2, h3, h4, p, label {
    color: #F8FAFC !important;
}

[data-testid="stMetric"] {
    background: #1E293B;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #475569;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: #CBD5E1 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: #38BDF8 !important;
    font-weight: bold !important;
}

.hero {
    background: linear-gradient(
        120deg, #312E81, #6D28D9, #2563EB
    );
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 38px;
    margin: 0;
}

.hero p {
    color: #E2E8F0 !important;
    font-size: 17px;
}

.emotion-card {
    padding: 22px;
    border-radius: 16px;
    text-align: center;
    margin-bottom: 10px;
    border: 1px solid #64748B;
}

.emotion-card h2 {
    font-size: 30px;
    color: white !important;
    margin: 0;
}

.emotion-card p {
    font-size: 19px;
    color: white !important;
    font-weight: bold;
    margin: 5px;
}

.result-card {
    padding: 25px;
    border-radius: 16px;
    text-align: center;
    margin: 15px 0;
}

.result-card h2,
.result-card p {
    color: white !important;
}

.stButton > button {
    background: linear-gradient(
        90deg, #7C3AED, #2563EB
    );
    color: white !important;
    border: 1px solid #818CF8;
    border-radius: 10px;
    font-weight: bold;
    min-height: 45px;
}

.stButton > button:hover {
    border: 1px solid #FFFFFF;
    color: white !important;
}

.footer {
    text-align: center;
    color: #94A3B8;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------
# LOAD TRAINED MODELS
# ---------------------------------

@st.cache_resource
def load_models():

    model = joblib.load(
        BASE_DIR / "models" / "svm_model.pkl"
    )

    vectorizer = joblib.load(
        BASE_DIR / "models" / "tfidf_vectorizer.pkl"
    )

    return model, vectorizer


model, vectorizer = load_models()

# ---------------------------------
# EMOTION CONFIGURATION
# ---------------------------------

emotions = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

emojis = {
    "Sadness": "😢",
    "Joy": "😊",
    "Love": "❤️",
    "Anger": "😡",
    "Fear": "😨",
    "Surprise": "😲",
    "Unknown": "❓"
}

colors = {
    "Sadness": "#2563EB",
    "Joy": "#CA8A04",
    "Love": "#DB2777",
    "Anger": "#DC2626",
    "Fear": "#7C3AED",
    "Surprise": "#EA580C",
    "Unknown": "#64748B"
}

MODEL_ACCURACY = 88.30

descriptions = {
    "Sadness": "Sorrow, disappointment and unhappiness.",
    "Joy": "Happiness, excitement and satisfaction.",
    "Love": "Affection, care and appreciation.",
    "Anger": "Frustration, irritation and resentment.",
    "Fear": "Worry, anxiety and uncertainty.",
    "Surprise": "Shock, amazement and unexpected events."
}

examples = {
    "Sadness": "I feel lonely and disappointed today.",
    "Joy": "I am so happy and excited today!",
    "Love": "I really love and appreciate you.",
    "Anger": "I am extremely frustrated and angry.",
    "Fear": "I am worried about what might happen.",
    "Surprise": "Wow! I never expected this!"
}

# ---------------------------------
# EMOTION PREDICTION
# ---------------------------------

def predict_emotion(text):

    cleaned = clean_text(str(text))

    if not cleaned:
        return "Unknown"

    features = vectorizer.transform([cleaned])

    if features.nnz == 0:
        return "Unknown"

    prediction = model.predict(features)[0]

    return emotions.get(int(prediction), "Unknown")

# ---------------------------------
# GET SVM DECISION SCORES
# ---------------------------------

def get_emotion_scores(text):

    cleaned = clean_text(str(text))

    if not cleaned:
        return None

    features = vectorizer.transform([cleaned])

    if features.nnz == 0:
        return None

    if not hasattr(model, "decision_function"):
        return None

    scores = model.decision_function(features)[0]

    if len(scores) != len(model.classes_):
        return None

    data = []

    for label, score in zip(model.classes_, scores):

        data.append({
            "Emotion": emotions.get(int(label), "Unknown"),
            "Decision Score": float(score)
        })

    return pd.DataFrame(data)

# ---------------------------------
# DISPLAY PREDICTION RESULT
# ---------------------------------

def show_result(emotion):

    if emotion == "Unknown":

        st.warning(
            "Unable to detect emotion. "
            "Please enter meaningful English text."
        )

        return

    icon = emojis[emotion]
    color = colors[emotion]

    st.markdown(
        f'<div class="result-card" '
        f'style="background:{color};">'
        f'<p>Detected Emotion</p>'
        f'<h2>{icon} {emotion}</h2>'
        f'</div>',
        unsafe_allow_html=True
    )

# ---------------------------------
# CHART DESIGN
# ---------------------------------

def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font=dict(
            color="#FFFFFF",
            size=15
        ),
        legend=dict(
            font=dict(color="#FFFFFF")
        ),
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=30
        ),
        height=400
    )

    return fig

# ---------------------------------
# EMOTION ANALYTICS
# ---------------------------------

def show_analytics(text):

    st.divider()

    st.subheader("📊 Emotion Analytics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model Accuracy",
        f"{MODEL_ACCURACY:.2f}%"
    )

    col2.metric(
        "Test Error Rate",
        f"{100 - MODEL_ACCURACY:.2f}%"
    )

    col3.metric(
        "Emotion Classes",
        "6"
    )

    scores = get_emotion_scores(text)

    if scores is None:

        st.info("Emotion scores are unavailable.")
        return

    scores = scores.sort_values(
        "Decision Score",
        ascending=False
    )

    st.subheader("📈 Emotion Score Analysis")

    st.caption(
        "SVM decision scores are not confidence percentages."
    )

    fig = px.bar(
        scores,
        x="Decision Score",
        y="Emotion",
        color="Emotion",
        color_discrete_map=colors,
        orientation="h",
        text_auto=".2f"
    )

    fig.update_layout(
        showlegend=False,
        yaxis=dict(
            categoryorder="total ascending"
        )
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    best = scores.iloc[0]

    st.success(
        f"Highest scoring emotion: "
        f"{best['Emotion']} | "
        f"Score: {best['Decision Score']:.2f}"
    )

    with st.expander("View Score Comparison"):

        st.dataframe(
            scores,
            use_container_width=True,
            hide_index=True
        )

    st.subheader("⚙️ Model Information")

    a, b = st.columns(2)

    a.metric("Algorithm", "Linear SVM")

    b.metric("Vectorization", "TF-IDF")

# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.title("🧠 AI Emotion Studio")

st.sidebar.caption("NLP Analytics Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "📝 Text Detection",
        "🖼️ Image Detection",
        "📊 Bulk CSV Analysis",
        "ℹ️ About Project"
    ]
)

st.sidebar.divider()

st.sidebar.success("Model: Linear SVM")

st.sidebar.metric(
    "Test Accuracy",
    f"{MODEL_ACCURACY:.2f}%"
)

# ---------------------------------
# MAIN HEADER
# ---------------------------------

st.markdown("""
<div class="hero">
    <h1>🧠 AI Emotion Studio</h1>
    <p>
    Intelligent emotion detection for social media
    posts using Machine Learning and NLP.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------
# DASHBOARD
# ---------------------------------

if page == "🏠 Dashboard":

    st.header("📊 Emotion Analytics Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Model Accuracy",
        f"{MODEL_ACCURACY:.2f}%"
    )

    c2.metric(
        "Error Rate",
        f"{100 - MODEL_ACCURACY:.2f}%"
    )

    c3.metric("Emotion Classes", "6")

    c4.metric("Input Methods", "3")

    st.divider()

    st.subheader("📈 Model Performance")

    performance = pd.DataFrame({
        "Result": ["Correct", "Incorrect"],
        "Percentage": [
            MODEL_ACCURACY,
            100 - MODEL_ACCURACY
        ]
    })

    fig = px.pie(
        performance,
        names="Result",
        values="Percentage",
        hole=0.65,
        color="Result",
        color_discrete_map={
            "Correct": "#38BDF8",
            "Incorrect": "#EF4444"
        }
    )

    fig.update_traces(
        textinfo="percent",
        textfont_size=18
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.caption(
        "Based on the reported model test accuracy."
    )

    st.divider()

    st.subheader("🎭 Supported Emotions")

    st.caption(
        "Click Explore to view emotion details "
        "and test an example post."
    )

    cols = st.columns(3)

    for i, emotion in enumerate(emotions.values()):

        with cols[i % 3]:

            st.markdown(
                f'<div class="emotion-card" '
                f'style="background:{colors[emotion]};">'
                f'<h2>{emojis[emotion]}</h2>'
                f'<p>{emotion}</p>'
                f'</div>',
                unsafe_allow_html=True
            )

            if st.button(
                f"Explore {emotion}",
                key=f"explore_{emotion}",
                use_container_width=True
            ):

                st.session_state["selected_emotion"] = emotion

                st.session_state.pop(
                    "example_result", None
                )

    # ---------------------------------
    # SELECTED EMOTION ANALYTICS
    # ---------------------------------

    if "selected_emotion" in st.session_state:

        selected = st.session_state["selected_emotion"]

        st.divider()

        st.subheader(
            f"{emojis[selected]} {selected} Analytics"
        )

        st.info(descriptions[selected])

        st.markdown("### Example Social Media Post")

        example_text = examples[selected]

        st.write(example_text)

        col1, col2, col3 = st.columns(3)

        col1.metric("Selected Emotion", selected)

        col2.metric(
            "Model Accuracy",
            f"{MODEL_ACCURACY:.2f}%"
        )

        col3.metric("Algorithm", "Linear SVM")

        if st.button(
            "Analyse Example Post",
            key="analyse_example"
        ):

            st.session_state["example_result"] = True

        if st.session_state.get("example_result"):

            prediction = predict_emotion(example_text)

            show_result(prediction)

            if prediction != "Unknown":

                show_analytics(example_text)

        if st.button(
            "Close Details",
            key="close_details"
        ):

            st.session_state.pop(
                "selected_emotion", None
            )

            st.session_state.pop(
                "example_result", None
            )

            st.rerun()

    st.divider()

    st.subheader("🚀 Available Features")

    st.markdown("""
    - Social media text emotion detection
    - Screenshot upload and OCR extraction
    - Bulk CSV emotion prediction
    - Interactive emotion analytics
    - Model performance visualization
    - Downloadable prediction results
    """)

# ---------------------------------
# TEXT DETECTION
# ---------------------------------

elif page == "📝 Text Detection":

    st.header("📝 Text Emotion Detection")

    user_text = st.text_area(
        "Enter Social Media Post",
        placeholder="Type or paste your post here...",
        height=180
    )

    if st.button("Detect Emotion"):

        if user_text.strip():

            emotion = predict_emotion(user_text)

            show_result(emotion)

            if emotion != "Unknown":

                show_analytics(user_text)

        else:

            st.warning("Please enter some text.")

# ---------------------------------
# IMAGE DETECTION
# ---------------------------------

elif page == "🖼️ Image Detection":

    st.header("🖼️ Screenshot Emotion Detection")

    st.write(
        "Upload a screenshot containing "
        "an English social media post."
    )

    uploaded_image = st.file_uploader(
        "Upload Post Screenshot",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image).convert("RGB")

        st.image(
            image,
            caption="Uploaded Screenshot",
            use_container_width=True
        )

        if st.button("Extract Text and Detect Emotion"):

            try:

                with st.spinner(
                    "Extracting and analysing text..."
                ):

                    extracted = extract_text(image)

                if extracted and extracted.strip():

                    st.subheader("Extracted Text")

                    st.write(extracted)

                    emotion = predict_emotion(extracted)

                    show_result(emotion)

                    if emotion != "Unknown":

                        show_analytics(extracted)

                else:

                    st.warning("No readable text found.")

            except Exception as e:

                st.error(f"OCR error: {e}")

# ---------------------------------
# BULK CSV ANALYSIS
# ---------------------------------

elif page == "📊 Bulk CSV Analysis":

    st.header("📊 Bulk Emotion Analysis")

    uploaded_file = st.file_uploader(
        "Upload CSV containing a text column",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if "text" not in df.columns:

                st.error("CSV must contain a text column.")

            elif df.empty:

                st.warning("CSV file is empty.")

            else:

                st.subheader("Dataset Preview")

                st.dataframe(
                    df.head(),
                    use_container_width=True
                )

                if st.button("Analyse All Posts"):

                    with st.spinner(
                        "Predicting emotions..."
                    ):

                        df["predicted_emotion"] = (
                            df["text"]
                            .fillna("")
                            .astype(str)
                            .apply(predict_emotion)
                        )

                    counts = (
                        df["predicted_emotion"]
                        .value_counts()
                        .rename_axis("Emotion")
                        .reset_index(name="Count")
                    )

                    st.divider()

                    st.subheader("📊 Emotion Analytics")

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Total Posts", len(df))

                    c2.metric(
                        "Model Accuracy",
                        f"{MODEL_ACCURACY:.2f}%"
                    )

                    c3.metric(
                        "Most Detected",
                        counts.iloc[0]["Emotion"]
                    )

                    st.subheader("Emotion Distribution")

                    fig = px.pie(
                        counts,
                        names="Emotion",
                        values="Count",
                        color="Emotion",
                        color_discrete_map=colors,
                        hole=0.55
                    )

                    st.plotly_chart(
                        style_chart(fig),
                        use_container_width=True
                    )

                    fig2 = px.bar(
                        counts,
                        x="Emotion",
                        y="Count",
                        color="Emotion",
                        color_discrete_map=colors,
                        text_auto=True
                    )

                    st.plotly_chart(
                        style_chart(fig2),
                        use_container_width=True
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        df,
                        use_container_width=True
                    )

                    csv = df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv,
                        file_name="emotion_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"CSV processing error: {e}")

# ---------------------------------
# ABOUT PROJECT
# ---------------------------------

elif page == "ℹ️ About Project":

    st.header("ℹ️ About the Project")

    st.markdown("""
    ### AI Emotion Detection System

    This application detects emotions expressed
    in English social media posts using Natural
    Language Processing and Machine Learning.

    ### Technologies Used

    - Python
    - Streamlit
    - Scikit-learn
    - Linear Support Vector Machine
    - TF-IDF Vectorization
    - EasyOCR
    - Plotly
    - Pandas

    ### Supported Emotions

    - 😢 Sadness
    - 😊 Joy
    - ❤️ Love
    - 😡 Anger
    - 😨 Fear
    - 😲 Surprise

    ### Model Performance

    Reported test accuracy: **88.30%**

    Predictions estimate emotions expressed
    in text, not a person's actual mental state.
    """)

# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.markdown("""
<div class="footer">
AI Emotion Studio | NLP & Machine Learning Project
</div>
""", unsafe_allow_html=True)