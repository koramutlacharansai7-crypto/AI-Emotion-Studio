import re
import pandas as pd

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Run preprocessing only when executed directly
if __name__ == "__main__":
    df = pd.read_csv("data/train.csv")
    df = df.drop_duplicates()
    df["cleaned_text"] = df["text"].apply(clean_text)

    df.to_csv("data/train_cleaned.csv", index=False)

    print("Text preprocessing completed!")