import os
import re
import json
import pandas as pd

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


# ============================================================
# AGRISATHI AI - TASK 1
# ML-BASED QUESTION UNDERSTANDING
# ============================================================

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE, "task2_train_verified.csv")


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("=" * 60)
print("AGRISATHI AI - TASK 1")
print("QUESTION UNDERSTANDING")
print("=" * 60)

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

required = ["Crop", "QueryType", "QueryText"]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

df = df.dropna(subset=required).copy()

for col in required:
    df[col] = df[col].astype(str).str.strip()

df = df[
    (df["Crop"] != "") &
    (df["QueryType"] != "") &
    (df["QueryText"] != "")
].copy()

print("Training records:", len(df))
print("Crop classes:", df["Crop"].nunique())
print("Category classes:", df["QueryType"].nunique())


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\u0900-\u097F\u0980-\u09FF"
                  r"\u0A80-\u0AFF\u0B80-\u0BFF\u0C00-\u0C7F\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


X = df["QueryText"].apply(clean_text)


# ============================================================
# MODEL CREATION
# ============================================================

def create_classifier():

    features = FeatureUnion([
        (
            "word_features",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=100000,
                sublinear_tf=True,
                min_df=1
            )
        ),
        (
            "character_features",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                max_features=150000,
                sublinear_tf=True,
                min_df=2
            )
        )
    ])

    model = Pipeline([
        ("features", features),
        ("classifier", LinearSVC(
            C=1.5,
            class_weight="balanced"
        ))
    ])

    return model


# Separate crop and category classifiers
print("\nTraining crop classifier...")

crop_model = create_classifier()
crop_model.fit(X, df["Crop"])

print("Crop classifier ready.")

print("\nTraining category classifier...")

category_model = create_classifier()
category_model.fit(X, df["QueryType"])

print("Category classifier ready.")


# ============================================================
# SCRIPT DETECTION
# ============================================================

def detect_script(query):

    text = str(query)

    native_pattern = (
        r"[\u0900-\u097F\u0980-\u09FF"
        r"\u0A80-\u0AFF\u0B80-\u0BFF\u0C00-\u0C7F]"
    )

    if re.search(native_pattern, text):
        return "Native"

    if re.search(r"[A-Za-z]", text):
        return "Roman"

    return "Unknown"


# ============================================================
# SPECIFIC ENTITY DETECTION
# ============================================================

ENTITY_KEYWORDS = {

    "fertilizer": [
        "fertilizer", "fertiliser", "urea", "dap", "npk",
        "potash", "manure", "nutrient", "khad", "khaad",
        "urvarak", "खाद", "उर्वरक", "यूरिया", "डीएपी",
        "पोटाश", "पोषक"
    ],

    "pest": [
        "pest", "insect", "caterpillar", "worm", "aphid",
        "borer", "thrips", "whitefly", "termite", "beetle",
        "keeda", "keede", "kida", "kide", "sundi", "illi",
        "कीट", "कीड़े", "कीड़ा", "इल्ली", "सुंडी", "दीमक"
    ],

    "disease": [
        "disease", "infection", "fungus", "fungal", "blight",
        "wilt", "rot", "rust", "mildew", "bimari", "rog",
        "रोग", "बीमारी", "फफूंद", "झुलसा", "सड़न"
    ],

    "irrigation": [
        "irrigation", "irrigate", "watering", "water",
        "moisture", "sinchai", "pani", "सिंचाई", "पानी", "जल"
    ],

    "seed": [
        "seed", "seeds", "sowing", "planting", "germination",
        "variety", "beej", "bij", "buvai", "buwai",
        "बीज", "बुवाई", "अंकुरण", "किस्म"
    ],

    "weather": [
        "weather", "rain", "rainfall", "temperature",
        "climate", "मौसम", "बारिश", "वर्षा", "तापमान"
    ],

    "market": [
        "market", "price", "mandi", "rate", "selling",
        "बाजार", "मंडी", "भाव", "कीमत"
    ],

    "scheme": [
        "scheme", "yojana", "subsidy", "government",
        "सरकारी योजना", "योजना", "सब्सिडी"
    ],

    "weed": [
        "weed", "weeds", "खरपतवार", "घास"
    ]
}


def detect_specific_entity(query):

    q = clean_text(query)

    for entity, keywords in ENTITY_KEYWORDS.items():
        for keyword in keywords:
            if clean_text(keyword) in q:
                return entity

    return "general"


# ============================================================
# QUESTION UNDERSTANDING
# ============================================================

def understand_question(query):

    cleaned = clean_text(query)

    if not cleaned:
        result = {
            "crop": "Unknown",
            "query_category": "Unknown",
            "specific_entity": "general"
        }
        return result, "Unknown"

    crop = crop_model.predict([cleaned])[0]
    category = category_model.predict([cleaned])[0]
    entity = detect_specific_entity(query)
    script = detect_script(query)

    result = {
        "crop": crop,
        "query_category": category,
        "specific_entity": entity
    }

    return result, script


# ============================================================
# OFFLINE DEMO
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("AGRISATHI AI - TASK 1 OFFLINE DEMO")
    print("=" * 60)

    print("Type 'exit' to stop.")

    while True:

        try:
            query = input("\nFarmer question: ").strip()

        except KeyboardInterrupt:
            print("\nExiting...")
            break

        if query.lower() == "exit":
            print("\nTask 1 stopped.")
            break

        if not query:
            continue

        result, script = understand_question(query)

        print("\nInput Script:", script)
        print("\nTask 1 Output:")

        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ))


if __name__ == "__main__":
    main()