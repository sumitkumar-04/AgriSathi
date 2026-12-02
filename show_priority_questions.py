
import pandas as pd

df = pd.read_csv("task2_review_flags.csv")

priority = df[df["review_priority"] == "HIGH"].copy()

columns = [
    "question",
    "predicted_crop",
    "crop_correct",
    "predicted_category",
    "category_correct",
    "similarity",
    "retrieved_question",
    "retrieved_answer",
    "automatic_flags"
]

priority[columns].to_csv(
    "task2_priority_questions.csv",
    index=False
)

print("High priority questions:", len(priority))
print("Created: task2_priority_questions.csv")

print("\nFirst 10 priority questions:")
print(priority[columns].head(10).to_string(index=False))
