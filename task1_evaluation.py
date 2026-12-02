import os
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from task1_question_understanding import (
    understand_question
)


# ============================================================
# CONFIG
# ============================================================

BASE = os.path.dirname(os.path.abspath(__file__))

TEST_FILE = os.path.join(BASE, "task2_test.csv")

print("\n" + "=" * 65)
print("AGRISATHI AI - TASK 1 EVALUATION")
print("=" * 65)


# ============================================================
# LOAD TEST DATA
# ============================================================

if not os.path.exists(TEST_FILE):
    raise FileNotFoundError(TEST_FILE)

test_df = pd.read_csv(TEST_FILE)

required = ["Crop", "QueryType", "QueryText"]

for col in required:
    if col not in test_df.columns:
        raise ValueError(f"Missing test column: {col}")

test_df = test_df.dropna(subset=required).copy()

test_df["Crop"] = test_df["Crop"].astype(str).str.strip()
test_df["QueryType"] = test_df["QueryType"].astype(str).str.strip()
test_df["QueryText"] = test_df["QueryText"].astype(str).str.strip()

print("Test records:", len(test_df))


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

predicted_crops = []
predicted_categories = []
scripts = []

print("\nGenerating predictions...")

for question in test_df["QueryText"]:

    result, script = understand_question(question)

    predicted_crops.append(result["crop"])
    predicted_categories.append(result["query_category"])
    scripts.append(script)

test_df["PredictedCrop"] = predicted_crops
test_df["PredictedCategory"] = predicted_categories
test_df["Script"] = scripts


# ============================================================
# OVERALL METRICS
# ============================================================

crop_accuracy = accuracy_score(
    test_df["Crop"],
    test_df["PredictedCrop"]
)

category_macro_f1 = f1_score(
    test_df["QueryType"],
    test_df["PredictedCategory"],
    average="macro",
    zero_division=0
)

category_accuracy = accuracy_score(
    test_df["QueryType"],
    test_df["PredictedCategory"]
)

print("\n" + "=" * 65)
print("OVERALL RESULTS")
print("=" * 65)

print(f"Crop Accuracy       : {crop_accuracy:.4f} ({crop_accuracy * 100:.2f}%)")
print(f"Category Accuracy   : {category_accuracy:.4f} ({category_accuracy * 100:.2f}%)")
print(f"Category Macro-F1   : {category_macro_f1:.4f}")


# ============================================================
# NATIVE AND ROMAN SCRIPT METRICS
# ============================================================

print("\n" + "=" * 65)
print("SCRIPT-WISE RESULTS")
print("=" * 65)

for script in ["Native", "Roman"]:

    subset = test_df[test_df["Script"] == script]

    if len(subset) == 0:
        print(f"\n{script}: No test records found.")
        continue

    crop_acc = accuracy_score(
        subset["Crop"],
        subset["PredictedCrop"]
    )

    category_f1 = f1_score(
        subset["QueryType"],
        subset["PredictedCategory"],
        average="macro",
        zero_division=0
    )

    category_acc = accuracy_score(
        subset["QueryType"],
        subset["PredictedCategory"]
    )

    print(f"\n{script} Script")
    print("-" * 40)
    print("Test samples       :", len(subset))
    print(f"Crop Accuracy      : {crop_acc:.4f} ({crop_acc * 100:.2f}%)")
    print(f"Category Accuracy  : {category_acc:.4f} ({category_acc * 100:.2f}%)")
    print(f"Category Macro-F1  : {category_f1:.4f}")


# ============================================================
# CATEGORY CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 65)
print("CATEGORY CLASSIFICATION REPORT")
print("=" * 65)

print(classification_report(
    test_df["QueryType"],
    test_df["PredictedCategory"],
    zero_division=0
))


# ============================================================
# SAVE PREDICTIONS
# ============================================================

OUTPUT_FILE = os.path.join(
    BASE,
    "task1_evaluation_results.csv"
)

test_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nPredictions saved to:")
print(OUTPUT_FILE)

print("\nTASK 1 EVALUATION COMPLETED.")