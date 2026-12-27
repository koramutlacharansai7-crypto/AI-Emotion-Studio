from datasets import load_dataset
import os

os.makedirs("data", exist_ok=True)

print("Downloading emotion dataset...")

dataset = load_dataset("dair-ai/emotion", "split")

for split in ["train", "validation", "test"]:
    dataset[split].to_csv(f"data/{split}.csv", index=False)

print("Dataset downloaded successfully!")
print(dataset)