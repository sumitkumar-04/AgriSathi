
import json

import task1_question_understanding as task1
import demo as task2


def run_agrisathi(query):

    query = query.strip()

    if not query:
        return

    print("\n" + "=" * 60)
    print("AGRISATHI AI - COMPLETE SYSTEM")
    print("=" * 60)

    # TASK 1: QUESTION UNDERSTANDING

    result, script = task1.understand_question(query)

    print("\nTASK 1: QUESTION UNDERSTANDING")
    print("Input Script:", script)

    print("\nPredicted Output:")
    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ))

    predicted_crop = result["crop"]

    # TASK 1 CROP -> TASK 2 CROP MATCHING

    original_detect_crop = task2.detect_crop

    generic_crops = [
        "Unknown",
        "Other",
        "Others",
        ""
    ]

    crop_exists = False

    if predicted_crop not in generic_crops:

        known_crops = task2.df["Crop"].astype(str).unique()

        crop_exists = any(
            str(source_crop).strip().lower()
            == str(predicted_crop).strip().lower()
            for source_crop in known_crops
        )

    if (
        crop_exists
        and original_detect_crop(query) is None
        and task2.detect_topic(query) not in task2.CROP_AGNOSTIC_TOPICS
    ):
        task2.detect_crop = lambda query: predicted_crop

    # TASK 2: SOURCE-BASED ANSWER GENERATION

    print("\nTASK 2: SOURCE-BASED ANSWER GENERATION")

    try:
        task2.ask_agriculture(query)

    except Exception as error:
        print("\nTask 2 Error:", error)
        task2.show_human_help()

    finally:
        task2.detect_crop = original_detect_crop


# MAIN TERMINAL

def main():

    print("\n" + "=" * 60)
    print("AGRISATHI AI - OFFLINE AGRICULTURE ASSISTANT")
    print("=" * 60)

    print("Task 1: Question Understanding")
    print("Task 2: Source-Based Answer Generation")
    print("\nType 'exit' to stop.")

    while True:

        try:
            query = input("\nFarmer Question: ").strip()

        except KeyboardInterrupt:
            print("\nAgriSathi stopped.")
            break

        if query.lower() == "exit":
            print("\nAgriSathi stopped.")
            break

        if query:
            run_agrisathi(query)


if __name__ == "__main__":
    main()
