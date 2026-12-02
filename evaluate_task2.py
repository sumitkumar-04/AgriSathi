
import os
import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE = os.path.dirname(os.path.abspath(__file__))

TRAIN_FILE = os.path.join(BASE, "task2_train.csv")
TEST_FILE = os.path.join(BASE, "task2_test.csv")
EMBED_FILE = os.path.join(BASE, "task2_train_embeddings.npy")

# Conservative threshold; review it after seeing evaluation results.
ABSTENTION_THRESHOLD = 0.65

print("Loading datasets...")

train = pd.read_csv(TRAIN_FILE).fillna("")
test = pd.read_csv(TEST_FILE).fillna("")

train_embeddings = np.load(EMBED_FILE)

if len(train) != len(train_embeddings):
    raise ValueError("Training data and embeddings do not match!")

required = ["Crop", "QueryType", "QueryText", "KccAns"]
for col in required:
    if col not in train.columns or col not in test.columns:
        raise ValueError(f"Missing required column: {col}")

print("Loading multilingual embedding model...")

model = SentenceTransformer(
    os.path.join(BASE, "multilingual_search_model")
)

# Normalize text for exact duplicate check
def normalize(text):
    text = str(text).lower().strip()
    return re.sub(r"\s+", " ", text)

train_questions = set(
    train["QueryText"].astype(str).map(normalize)
)

test_questions = set(
    test["QueryText"].astype(str).map(normalize)
)

overlap = train_questions.intersection(test_questions)

print("\nGenerating test embeddings...")

test_embeddings = model.encode(
    test["QueryText"].astype(str).tolist(),
    normalize_embeddings=True,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("\nEvaluating 100 test questions...")

predictions = []

for i, test_row in test.iterrows():

    query_vector = test_embeddings[i]

    scores = np.dot(train_embeddings, query_vector)

    top_indices = np.argsort(scores)[::-1][:5]

    best_index = int(top_indices[0])
    best_score = float(scores[best_index])

    retrieved = train.iloc[best_index]

    crop_correct = (
        normalize(retrieved["Crop"]) ==
        normalize(test_row["Crop"])
    )

    category_correct = (
        normalize(retrieved["QueryType"]) ==
        normalize(test_row["QueryType"])
    )

    top5_crop = any(
        normalize(train.iloc[j]["Crop"]) ==
        normalize(test_row["Crop"])
        for j in top_indices
    )

    top5_category = any(
        normalize(train.iloc[j]["QueryType"]) ==
        normalize(test_row["QueryType"])
        for j in top_indices
    )

    abstained = best_score < ABSTENTION_THRESHOLD

    if "answer_language" in test.columns:
        true_language = str(test_row["answer_language"])
    else:
        true_language = "Unknown"

    if "answer_language" in train.columns:
        retrieved_language = str(
            retrieved["answer_language"]
        )
    else:
        retrieved_language = "Unknown"

    predictions.append({
        "question": test_row["QueryText"],
        "true_crop": test_row["Crop"],
        "predicted_crop": retrieved["Crop"],
        "crop_correct": crop_correct,
        "true_category": test_row["QueryType"],
        "predicted_category": retrieved["QueryType"],
        "category_correct": category_correct,
        "top5_crop_match": top5_crop,
        "top5_category_match": top5_category,
        "similarity": best_score,
        "abstained": abstained,
        "true_language": true_language,
        "retrieved_language": retrieved_language,
        "language_match": (
            true_language == retrieved_language
        ),
        "retrieved_question": retrieved["QueryText"],
        "retrieved_answer": retrieved["KccAns"]
    })

results = pd.DataFrame(predictions)

results.to_csv(
    os.path.join(BASE, "task2_predictions.csv"),
    index=False,
    encoding="utf-8-sig"
)

# Overall metrics
total = len(results)

crop_accuracy = results["crop_correct"].mean() * 100
category_accuracy = results["category_correct"].mean() * 100

top5_crop_accuracy = results["top5_crop_match"].mean() * 100
top5_category_accuracy = results["top5_category_match"].mean() * 100

abstention_count = int(results["abstained"].sum())
abstention_rate = abstention_count / total * 100

accepted = results[~results["abstained"]]

if len(accepted):
    accepted_crop_accuracy = (
        accepted["crop_correct"].mean() * 100
    )
    accepted_category_accuracy = (
        accepted["category_correct"].mean() * 100
    )
else:
    accepted_crop_accuracy = 0
    accepted_category_accuracy = 0

language_match = results["language_match"].mean() * 100

# Report
report = []

report.append("AGRISATHI AI - TASK 2 EVALUATION")
report.append("=" * 50)
report.append(f"Total test questions: {total}")
report.append(f"Training records: {len(train)}")
report.append(f"Exact question overlap: {len(overlap)}")
report.append(f"Abstention threshold: {ABSTENTION_THRESHOLD}")
report.append("")

report.append("OVERALL RETRIEVAL METRICS")
report.append("-" * 40)
report.append(f"Top-1 crop accuracy: {crop_accuracy:.2f}%")
report.append(f"Top-1 category accuracy: {category_accuracy:.2f}%")
report.append(f"Top-5 crop match: {top5_crop_accuracy:.2f}%")
report.append(f"Top-5 category match: {top5_category_accuracy:.2f}%")
report.append("")

report.append("ABSTENTION")
report.append("-" * 40)
report.append(f"Abstained questions: {abstention_count}/{total}")
report.append(f"Abstention rate: {abstention_rate:.2f}%")
report.append(f"Accepted questions: {len(accepted)}")
report.append(
    f"Accepted crop accuracy: {accepted_crop_accuracy:.2f}%"
)
report.append(
    f"Accepted category accuracy: {accepted_category_accuracy:.2f}%"
)
report.append("")

report.append("LANGUAGE MATCH")
report.append("-" * 40)
report.append(
    f"Retrieved source language match: {language_match:.2f}%"
)
report.append("")

report.append("LANGUAGE-WISE RESULTS")
report.append("-" * 40)

for language, group in results.groupby("true_language"):

    report.append(f"\nLanguage: {language}")
    report.append(f"Questions: {len(group)}")
    report.append(
        f"Crop accuracy: {group['crop_correct'].mean() * 100:.2f}%"
    )
    report.append(
        f"Category accuracy: {group['category_correct'].mean() * 100:.2f}%"
    )
    report.append(
        f"Abstention rate: {group['abstained'].mean() * 100:.2f}%"
    )
    report.append(
        f"Language match: {group['language_match'].mean() * 100:.2f}%"
    )

report.append("")
report.append("IMPORTANT LIMITATIONS")
report.append("-" * 40)
report.append(
    "These metrics evaluate retrieval, not factual groundedness."
)
report.append(
    "Language match checks source metadata, not generated answer language."
)
report.append(
    "Groundedness and answer correctness require source-level human review."
)
report.append(
    "The abstention threshold is a configurable baseline, not a calibrated value."
)

report_text = "\n".join(report)

with open(
    os.path.join(BASE, "task2_evaluation_report.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write(report_text)

print("\n" + report_text)

print("\nCreated files:")
print("1. task2_predictions.csv")
print("2. task2_evaluation_report.txt")
print("\nTask 2 retrieval evaluation completed.")
