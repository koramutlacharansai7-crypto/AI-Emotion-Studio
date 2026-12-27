import pandas as pd

# Load training dataset
df = pd.read_csv("data/train.csv")

# Emotion labels
emotion_labels = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

# Convert labels into emotion names
df["emotion"] = df["label"].map(emotion_labels)

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nEmotion Distribution:")
print(df["emotion"].value_counts())

print("\nDataset Information:")
df.info()

print("\nDataset analysis completed!")