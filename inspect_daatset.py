
from datasets import load_from_disk

dataset = load_from_disk("data/raw/tinystories")

print("Available splits:", dataset.keys())

print("\nTraining samples:", len(dataset["train"]))

print("\nFirst story:")
print(dataset["train"][0]["text"])

print("\nDataset columns:")
print(dataset["train"].column_names)
