
import pandas as pd

df = pd.read_csv("task2_train.csv").fillna("")

tests = {
    "MAIZE": "maize",
    "PADDY": "paddy"
}

for title, crop_word in tests.items():

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    rows = df[
        df["Crop"].astype(str).str.lower().str.contains(
            crop_word, na=False
        )
    ]

    if title == "MAIZE":
        rows = rows[
            rows["QueryType"].astype(str).str.contains(
                "fertilizer|nutrient",
                case=False,
                na=False
            )
        ]

    else:
        rows = rows[
            rows["QueryType"].astype(str).str.contains(
                "plant protection|disease",
                case=False,
                na=False
            )
        ]

    for _, row in rows.head(5).iterrows():

        print("\nQueryType:", row["QueryType"])
        print("QueryText:", row["QueryText"])
        print("Language:", repr(row["answer_language"]))
        print("Answer:", str(row["KccAns"])[:500])
        print("-" * 50)
