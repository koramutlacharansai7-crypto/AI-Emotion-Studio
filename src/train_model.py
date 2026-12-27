import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load TF-IDF features and labels
X = joblib.load("models/tfidf_features.pkl")
y = joblib.load("models/target_labels.pkl")

# Create Naive Bayes model
model = MultinomialNB()

# Train the model
model.fit(X, y)

# Make predictions
y_pred = model.predict(X)

# Calculate training accuracy
accuracy = accuracy_score(y, y_pred)

print("Naive Bayes Training Accuracy:",
      round(accuracy * 100, 2), "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y, y_pred))

# Save trained model
joblib.dump(model, "models/naive_bayes_model.pkl")

print("\nNaive Bayes model trained and saved successfully!")