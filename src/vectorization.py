import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned dataset
df = pd.read_csv("data/train_cleaned.csv")

# Handle empty text
df["cleaned_text"] = df["cleaned_text"].fillna("")

# Input and target
X = df["cleaned_text"]
y = df["label"]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_tfidf = vectorizer.fit_transform(X)

# Save vectorizer
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

# Save transformed features and labels
joblib.dump(X_tfidf, "models/tfidf_features.pkl")
joblib.dump(y, "models/target_labels.pkl")

# Display results
print("TF-IDF Matrix Shape:", X_tfidf.shape)

print("\nFirst 20 Features:")
print(vectorizer.get_feature_names_out()[:20])

print("\nVectorization completed successfully!")