
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# Load original KCC dataset
df = pd.read_csv("kcc_qa_dataset.csv")
df = df.dropna(subset=["QueryText", "KccAns"]).reset_index(drop=True)

# Select 100 records for Task 2 testing
test_df = df.sample(n=100, random_state=42)
train_df = df.drop(test_df.index).reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# Save separate datasets
train_df.to_csv("task2_train.csv", index=False)
test_df.to_csv("task2_test.csv", index=False)

print("Training records:", len(train_df))
print("Testing records:", len(test_df))

# Generate embeddings ONLY for training records
model = SentenceTransformer(
    "multilingual_search_model",
    device="cpu"
)

embeddings = model.encode(
    train_df["QueryText"].astype(str).tolist(),
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

np.save("task2_train_embeddings.npy", embeddings)

print("\nTask 2 split completed successfully.")
print("Created:")
print("1. task2_train.csv")
print("2. task2_test.csv")
print("3. task2_train_embeddings.npy")
