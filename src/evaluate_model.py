import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report

# Load test dataset
df = pd.read_csv("data/test.csv")

# Load vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Transform test data
X_test = vectorizer.transform(df["text"].fillna(""))
y_test = df["label"]

# Load trained models
models = {
    "Naive Bayes": "models/naive_bayes_model.pkl",
    "Logistic Regression": "models/logistic_regression_model.pkl",
    "SVM": "models/svm_model.pkl"
}

results = []

for name, path in models.items():

    model = joblib.load(path)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n", name)
    print("Test Accuracy:", round(accuracy * 100, 2), "%")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy (%)": round(accuracy * 100, 2)
    })

# Save comparison
comparison = pd.DataFrame(results)

comparison.to_csv("reports/model_comparison.csv", index=False)

print("\nModel Comparison:")
print(comparison)