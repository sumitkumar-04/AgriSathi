
import numpy as np
import pandas as pd

TRAIN_FILE = "task2_train.csv"
EMBED_FILE = "task2_train_embeddings.npy"

OUTPUT_CSV = "task2_train_verified.csv"
OUTPUT_EMBED = "task2_train_verified_embeddings.npy"

df = pd.read_csv(TRAIN_FILE).fillna("")
embeddings = np.load(EMBED_FILE)

if len(df) != len(embeddings):
    raise ValueError(
        f"Row mismatch: CSV={len(df)}, embeddings={len(embeddings)}"
    )

def dominant_script(text):
    counts = {
        "Devanagari": 0,
        "Latin": 0,
        "Gujarati": 0,
        "Tamil": 0,
        "Telugu": 0,
        "Gurmukhi": 0,
        "Bengali": 0
    }

    for ch in str(text):
        cp = ord(ch)

        if 0x0900 <= cp <= 0x097F:
            counts["Devanagari"] += 1
        elif 0x0041 <= cp <= 0x024F:
            counts["Latin"] += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            counts["Gujarati"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["Tamil"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["Telugu"] += 1
        elif 0x0A00 <= cp <= 0x0A7F:
            counts["Gurmukhi"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["Bengali"] += 1

    total = sum(counts.values())

    if total == 0:
        return "Unknown"

    script = max(counts, key=counts.get)

    if counts[script] / total < 0.60:
        return "Mixed"

    return script

def is_verified(row):
    label = str(row["answer_language"]).strip().lower()
    script = dominant_script(row["KccAns"])

    if label == "hindi/devanagari":
        return script == "Devanagari"

    if label == "english/roman":
        return script == "Latin"

    return False

mask = df.apply(is_verified, axis=1).to_numpy()

clean_df = df.loc[mask].reset_index(drop=True)
clean_embeddings = embeddings[mask]

clean_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
np.save(OUTPUT_EMBED, clean_embeddings)

print("=" * 55)
print("AGRISATHI - VERIFIED TRAINING DATA")
print("=" * 55)

print("Original training rows:", len(df))
print("Verified Hindi/English rows:", len(clean_df))
print("Excluded rows:", len(df) - len(clean_df))
print("Embedding shape:", clean_embeddings.shape)

print("\nLanguage distribution:")
print(clean_df["answer_language"].value_counts().to_string())

print("\nCreated:")
print(OUTPUT_CSV)
print(OUTPUT_EMBED)
print("\nOriginal train, test and embedding files unchanged.")
