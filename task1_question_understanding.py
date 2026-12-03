import hashlib
import os
import re
import json
import tempfile

import joblib
import pandas as pd
from sklearn import __version__ as sklearn_version

from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


# ============================================================
# AGRISATHI AI - TASK 1
# ML-BASED QUESTION UNDERSTANDING
# ============================================================

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE, "task2_train_verified.csv")
CACHE_DIR = os.path.join(BASE, ".cache")
CACHE_FILE = os.path.join(CACHE_DIR, "task1_classifiers.joblib")
CACHE_VERSION = 1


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
DATA_FINGERPRINT = hashlib.sha256(
    pd.util.hash_pandas_object(df[required], index=True).values.tobytes()
).hexdigest()


# ============================================================
# MODEL CREATION
# ============================================================

def create_feature_extractor():
    return FeatureUnion([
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


def load_or_train_classifiers():
    if os.path.exists(CACHE_FILE):
        cache = joblib.load(CACHE_FILE)
        if (
            cache.get("cache_version") == CACHE_VERSION
            and cache.get("sklearn_version") == sklearn_version
            and cache.get("data_fingerprint") == DATA_FINGERPRINT
        ):
            print("\nLoaded cached question-understanding classifiers.")
            return (
                cache["feature_extractor"],
                cache["crop_model"],
                cache["category_model"],
            )

    print("\nTraining question-understanding classifiers...")

    feature_extractor = create_feature_extractor()
    training_features = feature_extractor.fit_transform(X)

    crop_model = LinearSVC(C=1.5, class_weight="balanced")
    crop_model.fit(training_features, df["Crop"])

    category_model = LinearSVC(C=1.5, class_weight="balanced")
    category_model.fit(training_features, df["QueryType"])

    os.makedirs(CACHE_DIR, exist_ok=True)
    file_descriptor, temporary_file = tempfile.mkstemp(dir=CACHE_DIR)
    os.close(file_descriptor)
    try:
        joblib.dump(
            {
                "cache_version": CACHE_VERSION,
                "sklearn_version": sklearn_version,
                "data_fingerprint": DATA_FINGERPRINT,
                "feature_extractor": feature_extractor,
                "crop_model": crop_model,
                "category_model": category_model,
            },
            temporary_file,
        )
        os.replace(temporary_file, CACHE_FILE)
    finally:
        if os.path.exists(temporary_file):
            os.remove(temporary_file)

    print("Question-understanding classifiers ready.")
    return feature_extractor, crop_model, category_model


feature_extractor, crop_model, category_model = load_or_train_classifiers()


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

    features = feature_extractor.transform([cleaned])
    crop = crop_model.predict(features)[0]
    category = category_model.predict(features)[0]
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