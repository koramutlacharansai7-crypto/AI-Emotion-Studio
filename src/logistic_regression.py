import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load TF-IDF features and labels
X = joblib.load("models/tfidf_features.pkl")
y = joblib.load("models/target_labels.pkl")

# Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train the model
model.fit(X, y)

# Make predictions
y_pred = model.predict(X)

# Calculate training accuracy
accuracy = accuracy_score(y, y_pred)

print("Logistic Regression Training Accuracy:",
      round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y, y_pred))

# Save trained model
joblib.dump(model, "models/logistic_regression_model.pkl")

print("\nLogistic Regression model saved successfully!")