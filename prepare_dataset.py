
import os
import numpy as np
import tiktoken

from datasets import load_from_disk
from tqdm import tqdm

\
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR, "data", "raw", "tinystories"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

# Automatically create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)


print("\nLoading TinyStories dataset...")

dataset = load_from_disk(DATASET_PATH)

print("Dataset loaded successfully!")
print("Available splits:", dataset.keys())


TRAIN_SAMPLES = 10000
VAL_SAMPLES = 1000

train_data = dataset["train"].select(
    range(min(TRAIN_SAMPLES, len(dataset["train"])))
)

val_data = dataset["validation"].select(
    range(min(VAL_SAMPLES, len(dataset["validation"])))
)

print("\nTraining samples:", len(train_data))
print("Validation samples:", len(val_data))



print("\nLoading GPT-2 tokenizer...")

enc = tiktoken.get_encoding("gpt2")

print("Tokenizer loaded!")
print("Vocabulary size:", enc.n_vocab)


def encode_split(data, output_file):

    all_tokens = []

    print(f"\nProcessing {output_file}...")

    for example in tqdm(data):

        text = example["text"].strip()

        # Skip empty stories
        if not text:
            continue

        # Convert text into token IDs
        tokens = enc.encode_ordinary(text)

        # Add end-of-text token
        tokens.append(enc.eot_token)

        all_tokens.extend(tokens)

    # Convert tokens into NumPy array
    tokens_array = np.array(
        all_tokens,
        dtype=np.uint16
    )

    # Save binary file
    tokens_array.tofile(output_file)

    print("\nSaved successfully!")
    print("File:", output_file)
    print("Total tokens:", len(tokens_array))
    print("File size:", round(
        tokens_array.nbytes / (1024 * 1024), 2
    ), "MB")



train_output = os.path.join(
    OUTPUT_DIR, "train.bin"
)

encode_split(train_data, train_output)


val_output = os.path.join(
    OUTPUT_DIR, "val.bin"
)

encode_split(val_data, val_output)


print("\n" + "=" * 45)
print("DATASET PREPARATION COMPLETED!")
print("=" * 45)

print("\nGenerated files:")

print("Training:", train_output)
print("Validation:", val_output)

print("\nYour NanoGPT dataset is ready!")
