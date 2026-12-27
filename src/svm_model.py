import joblib
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# Load TF-IDF features and labels
X = joblib.load("models/tfidf_features.pkl")
y = joblib.load("models/target_labels.pkl")

# Create SVM model
model = LinearSVC(
    max_iter=5000,
    random_state=42
)

# Train the model
model.fit(X, y)

# Make predictions
y_pred = model.predict(X)

# Calculate training accuracy
accuracy = accuracy_score(y, y_pred)

print("SVM Training Accuracy:",
      round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y, y_pred))

# Save trained model
joblib.dump(model, "models/svm_model.pkl")

print("\nSVM model saved successfully!")