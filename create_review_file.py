
import pandas as pd

# Load existing Task 2 predictions
df = pd.read_csv("task2_predictions.csv")

# Prepare human review columns
df["grounded_yes_no"] = ""
df["answer_correct_yes_no"] = ""
df["answer_language_correct_yes_no"] = ""
df["should_abstain_yes_no"] = ""
df["review_notes"] = ""

# Add automatic warning for wrong crop retrieval
df["automatic_warning"] = df.apply(
    lambda row: (
        "WRONG CROP RETRIEVED"
        if not row["crop_correct"]
        else "CHECK SOURCE SUPPORT"
    ),
    axis=1
)

# Save review file
df.to_csv("task2_human_review.csv", index=False)

print("Human review file created successfully!")
print("Total questions:", len(df))
print("File: task2_human_review.csv")
print("\nReview columns added:")
print([
    "grounded_yes_no",
    "answer_correct_yes_no",
    "answer_language_correct_yes_no",
    "should_abstain_yes_no",
    "review_notes"
])
