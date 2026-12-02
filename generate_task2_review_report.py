
import pandas as pd
import re

INPUT_FILE = "task2_human_review.csv"
OUTPUT_FILE = "task2_review_flags.csv"
REPORT_FILE = "task2_review_summary.txt"

# This is an initial review threshold, not a calibrated safety threshold.
SIMILARITY_THRESHOLD = 0.65

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "question",
    "predicted_crop",
    "crop_correct",
    "true_category",
    "predicted_category",
    "category_correct",
    "similarity",
    "abstained",
    "true_language",
    "retrieved_language",
    "language_match",
    "retrieved_answer"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")


def to_bool(value):
    if pd.isna(value):
        return False

    return str(value).strip().lower() in [
        "true", "1", "yes", "y"
    ]


def is_empty(value):
    return pd.isna(value) or str(value).strip() == ""


# Convert numeric similarity safely
df["similarity"] = pd.to_numeric(
    df["similarity"], errors="coerce"
)

flags = []
priorities = []
abstention_reviews = []

for _, row in df.iterrows():

    current_flags = []

    crop_wrong = not to_bool(row["crop_correct"])
    language_wrong = not to_bool(row["language_match"])
    already_abstained = to_bool(row["abstained"])

    similarity = row["similarity"]

    answer = str(row["retrieved_answer"]).lower()

    # Wrong crop
    if crop_wrong:
        current_flags.append("WRONG CROP RETRIEVED")

    # Language mismatch
    if language_wrong:
        current_flags.append("SOURCE LANGUAGE MISMATCH")

    # Low similarity
    if pd.notna(similarity) and similarity < SIMILARITY_THRESHOLD:
        current_flags.append("LOW SIMILARITY - VERIFY SOURCE")

    # Existing abstention
    if already_abstained:
        current_flags.append("SYSTEM ABSTAINED")

    # Flag agricultural chemical advice for human verification.
    chemical_terms = [
        "pesticide", "insecticide", "fungicide",
        "कीटनाशक", "फफूंदनाशक", "दवा का छिड़काव",
        "spray", "छिड़काव", "छिड़काव",
        "ml/litre", "ml per litre",
        "प्रति लीटर", "प्रति एकड़", "प्रति एकर"
    ]

    if any(term in answer for term in chemical_terms):
        current_flags.append(
            "AGRICULTURAL CHEMICAL ADVICE - VERIFY SOURCE AND SAFETY"
        )

    if not current_flags:
        current_flags.append("NO AUTOMATIC WARNING - HUMAN REVIEW STILL REQUIRED")

    # Priority is for review order, not a correctness verdict.
    if crop_wrong or language_wrong:
        priority = "HIGH"
    elif (
        pd.notna(similarity)
        and similarity < SIMILARITY_THRESHOLD
    ):
        priority = "HIGH"
    elif any("CHEMICAL ADVICE" in x for x in current_flags):
        priority = "HIGH"
    else:
        priority = "NORMAL"

    # Suggest checking abstention; do not automatically label as correct.
    if crop_wrong or language_wrong or already_abstained:
        abstention_review = "CHECK WHETHER ABSTENTION WAS REQUIRED"
    elif pd.notna(similarity) and similarity < SIMILARITY_THRESHOLD:
        abstention_review = "CHECK SOURCE BEFORE ANSWERING"
    else:
        abstention_review = "HUMAN REVIEW REQUIRED"

    flags.append("; ".join(current_flags))
    priorities.append(priority)
    abstention_reviews.append(abstention_review)


df["automatic_flags"] = flags
df["review_priority"] = priorities
df["abstention_review"] = abstention_reviews

# Save flagged predictions separately.
df.to_csv(OUTPUT_FILE, index=False)

# Summary counts
total = len(df)
wrong_crop = sum(~df["crop_correct"].map(to_bool))
wrong_category = sum(~df["category_correct"].map(to_bool))
language_mismatch = sum(~df["language_match"].map(to_bool))
abstained_count = sum(df["abstained"].map(to_bool))
high_priority = sum(df["review_priority"] == "HIGH")

chemical_flagged = sum(
    df["automatic_flags"].str.contains(
        "CHEMICAL ADVICE", na=False
    )
)

low_similarity = sum(
    df["automatic_flags"].str.contains(
        "LOW SIMILARITY", na=False
    )
)

# Count manual review completion
manual_columns = [
    "grounded_yes_no",
    "answer_correct_yes_no",
    "answer_language_correct_yes_no",
    "should_abstain_yes_no"
]

for col in manual_columns:
    if col not in df.columns:
        df[col] = ""

review_completed = sum(
    all(not is_empty(row[col]) for col in manual_columns)
    for _, row in df.iterrows()
)

# Generate text report
report = f"""
AGRISATHI AI - TASK 2 AUTOMATIC REVIEW FLAGS
================================================

Total questions: {total}

AUTOMATIC REVIEW FLAGS
--------------------------------
Wrong crop retrieval: {wrong_crop}
Wrong category retrieval: {wrong_category}
Source language mismatch: {language_mismatch}
Low similarity warnings: {low_similarity}
Agricultural chemical advice flagged: {chemical_flagged}
Already abstained: {abstained_count}
High priority for human review: {high_priority}

MANUAL REVIEW PROGRESS
--------------------------------
Fully reviewed questions: {review_completed}
Pending questions: {total - review_completed}

IMPORTANT LIMITATIONS
--------------------------------
1. Automatic flags are warnings, not final correctness labels.
2. Low similarity threshold is an initial configurable baseline.
3. Chemical advice flags require human source and safety verification.
4. Groundedness cannot be established by keyword matching.
5. No final answer correctness score is calculated automatically.
6. Human review is required before reporting groundedness.

Created files:
1. {OUTPUT_FILE}
2. {REPORT_FILE}
"""

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    f.write(report)

print(report)
print("Review files generated successfully!")
