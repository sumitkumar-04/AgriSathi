
import pandas as pd
import re
from pathlib import Path

INPUT = "kcc_qa_dataset.csv"
OUTPUT = "kcc_qa_cleaned.csv"
REVIEW = "dataset_review.csv"

df = pd.read_csv(INPUT).fillna("")

def script_counts(text):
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

    return counts

def check_language(row):
    answer = str(row["KccAns"])
    label = str(row["answer_language"]).lower()

    counts = script_counts(answer)
    total = sum(counts.values())

    if not answer.strip():
        return "EMPTY_ANSWER"

    if total == 0:
        return "NO_DETECTED_SCRIPT"

    dominant = max(counts, key=counts.get)

    expected = {
        "hindi/devanagari": "Devanagari",
        "english/roman": "Latin",
        "gujarati": "Gujarati",
        "tamil": "Tamil",
        "telugu": "Telugu"
    }

    if label in expected:
        if dominant != expected[label]:
            return "SCRIPT_LABEL_MISMATCH"

    if label == "other":
        return "OTHER_LANGUAGE_REVIEW"

    if counts[dominant] / total < 0.60:
        return "MIXED_SCRIPT_REVIEW"

    return "SCRIPT_OK"

df["cleaning_status"] = df.apply(check_language, axis=1)

# Preserve original data; only exclude clearly unusable records.
exclude = ["EMPTY_ANSWER", "NO_DETECTED_SCRIPT",
           "SCRIPT_LABEL_MISMATCH"]

cleaned = df[~df["cleaning_status"].isin(exclude)].copy()

df.to_csv(REVIEW, index=False, encoding="utf-8-sig")
cleaned.drop(columns=["cleaning_status"]).to_csv(
    OUTPUT, index=False, encoding="utf-8-sig"
)

print("=" * 55)
print("AGRISATHI DATA CLEANING REPORT")
print("=" * 55)
print("Original records:", len(df))
print("\nCleaning status:")
print(df["cleaning_status"].value_counts().to_string())
print("\nRecords retained:", len(cleaned))
print("Records flagged:", len(df) - len(cleaned))
print("\nCreated files:")
print(OUTPUT)
print(REVIEW)
print("\nOriginal dataset remains unchanged.")
