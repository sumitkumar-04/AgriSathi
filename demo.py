
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import re
import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoModel,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    PreTrainedTokenizerFast
)

# ============================================================
# CONFIG
# ============================================================

BASE = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device("cpu")

KCC_NUMBER = "1800-180-1551"

MIN_SIMILARITY = 0.65
MIN_OVERLAP = 0.20
TOP_K = 5

SEARCH_PATH = os.path.join(BASE, "multilingual_search_model")
EN_INDIC_PATH = os.path.join(BASE, "models", "indictrans2-en-indic")
INDIC_EN_PATH = os.path.join(BASE, "models", "indictrans2-indic-en")

DATA_FILE = os.path.join(BASE, "task2_train_verified.csv")
EMBED_FILE = os.path.join(
    BASE, "task2_train_verified_embeddings.npy"
)

# ============================================================
# LOAD VERIFIED RETRIEVAL DATA
# ============================================================

print("Loading verified knowledge base...")

df = pd.read_csv(DATA_FILE).fillna("")
embeddings = np.load(EMBED_FILE).astype(np.float32)

if len(df) != len(embeddings):
    raise ValueError("Dataset and embeddings mismatch")

if embeddings.shape[1] != 384:
    raise ValueError("Expected 384-dimensional embeddings")

norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings /= np.maximum(norms, 1e-12)

print("Knowledge records:", len(df))

# ============================================================
# SCRIPT DETECTION
# ============================================================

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


def dominant_script(text):

    counts = script_counts(text)
    total = sum(counts.values())

    if total == 0:
        return "Unknown"

    script = max(counts, key=counts.get)

    if counts[script] / total < 0.60:
        return "Mixed"

    return script


def source_language(row):

    label = str(row["answer_language"]).strip().lower()
    script = dominant_script(row["KccAns"])

    if label == "hindi/devanagari" and script == "Devanagari":
        return "Hindi"

    if label == "english/roman" and script == "Latin":
        return "English"

    return "Unknown"


# ============================================================
# LOAD BERT SEARCH MODEL
# ============================================================

print("Loading BERT...")

search_tokenizer = PreTrainedTokenizerFast(
    tokenizer_file=os.path.join(SEARCH_PATH, "tokenizer.json"),
    unk_token="<unk>",
    pad_token="<pad>",
    cls_token="<s>",
    sep_token="</s>",
    mask_token="<mask>"
)

search_model = AutoModel.from_pretrained(
    SEARCH_PATH,
    local_files_only=True
).to(DEVICE)

search_model.eval()


def create_embedding(text):

    inputs = search_tokenizer(
        [str(text)],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        output = search_model(**inputs)

        hidden = output.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)

        pooled = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

    vector = pooled[0].cpu().numpy().astype(np.float32)
    norm = np.linalg.norm(vector)

    return vector / max(norm, 1e-12)


# ============================================================
# LOAD INDIC TRANS MODELS
# ============================================================

print("Loading IndicTrans2...")

en_tokenizer = AutoTokenizer.from_pretrained(
    EN_INDIC_PATH,
    trust_remote_code=True,
    local_files_only=True
)

en_model = AutoModelForSeq2SeqLM.from_pretrained(
    EN_INDIC_PATH,
    trust_remote_code=True,
    local_files_only=True
).to(DEVICE)

indic_tokenizer = AutoTokenizer.from_pretrained(
    INDIC_EN_PATH,
    trust_remote_code=True,
    local_files_only=True
)

indic_model = AutoModelForSeq2SeqLM.from_pretrained(
    INDIC_EN_PATH,
    trust_remote_code=True,
    local_files_only=True
).to(DEVICE)

en_model.eval()
indic_model.eval()


def translate_text(text, source, target):

    if source == target:
        return text

    if source == "Hindi" and target == "English":
        tagged = "hin_Deva eng_Latn " + text
        tokenizer = indic_tokenizer
        model = indic_model

    elif source == "English" and target == "Hindi":
        tagged = "eng_Latn hin_Deva " + text
        tokenizer = en_tokenizer
        model = en_model

    else:
        return None

    inputs = tokenizer(
        [tagged],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            num_beams=3,
            max_length=256
        )

    result = tokenizer.batch_decode(
        output,
        skip_special_tokens=True
    )[0].strip()

    return result if result else None


# ============================================================
# CROP ALIASES
# ============================================================

CROP_ALIASES = {
    "Maize (Makka)": [
        "maize", "corn", "makka", "मक्का", "मकई"
    ],
    "Paddy (Dhan)": [
        "paddy", "rice", "dhan", "धान", "चावल"
    ],
    "Wheat": ["wheat", "gehun", "गेहूं", "गेहूँ"],
    "Mustard": ["mustard", "sarson", "सरसों"],
    "Cotton (Kapas)": ["cotton", "kapas", "कपास"],
    "Potato": ["potato", "aloo", "आलू"],
    "Tomato": ["tomato", "tamatar", "टमाटर"],
    "Bengal Gram": [
        "chickpea", "chick pea", "chana", "bengal gram", "चना"
    ],
    "Groundnut": ["groundnut", "peanut", "moongphali", "मूंगफली"],
    "Black Gram": [
        "black gram", "urd bean", "blackgram",
        "urad", "urd", "उड़द"
    ],
    "Soybean": ["soybean", "soya", "सोयाबीन"],
    "Brinjal": ["brinjal", "eggplant", "baingan", "बैंगन"],
    "Cucumber": ["cucumber", "kheera", "खीरा"],
    "Chillies": ["chillies", "chilli", "chili", "mirch", "मिर्च"],
    "Mango": ["mango", "aam", "आम"],
    "Onion": ["onion", "pyaz", "प्याज"],
    "Sugarcane": ["sugarcane", "ganna", "गन्ना"],
    "Green Gram": ["green gram", "moong bean", "moong", "मूंग"],
    "Jatropha": ["jatropha", "ratanjot", "रतनजोत"],
    "Bitter Gourd": ["bitter gourd", "karela", "करेला"],
    "Bhindi": ["bhindi", "okra", "ladysfinger", "भिंडी"]
}


def contains_alias(text, alias):

    pattern = r"(?<!\w)" + re.escape(alias.lower()) + r"(?!\w)"

    return bool(re.search(pattern, str(text).lower()))


def detect_crop(query):

    matches = []

    for crop, aliases in CROP_ALIASES.items():

        if any(contains_alias(query, a) for a in aliases):
            matches.append(crop)

    if len(matches) != 1:
        return None

    return matches[0]


def crop_matches(row_crop, detected_crop):

    value = str(row_crop).lower()

    if value in ["others", "nan", ""]:
        return False

    return any(
        contains_alias(value, alias)
        for alias in CROP_ALIASES[detected_crop]
    )


# ============================================================
# QUESTION LANGUAGE
# ============================================================

def detect_language(query):

    if re.search(r"[\u0B80-\u0BFF]", query):
        return "Unsupported"

    if re.search(r"[\u0A80-\u0AFF]", query):
        return "Unsupported"

    if re.search(r"[\u0C00-\u0C7F]", query):
        return "Unsupported"

    if re.search(r"[\u0900-\u097F]", query):
        return "Hindi"

    roman_hindi = {
        "mein", "kaise", "kya", "hai", "hain",
        "khad", "fasal", "rog", "pani", "beej",
        "kaun", "kab", "kitna", "batao", "karo"
    }

    words = set(re.findall(r"[a-z]+", query.lower()))

    if len(words.intersection(roman_hindi)) >= 2:
        return "Roman Hindi"

    return "English"


# ============================================================
# TOPIC DETECTION
# ============================================================

TOPICS = {
    "Nutrient Management": [
        "fertilizer", "fertiliser", "nutrient", "manure",
        "खाद", "उर्वरक", "khad", "khaad"
    ],
    "Disease Management": [
        "disease", "fungus", "fungal", "blight",
        "blast", "rot", "रोग", "बीमारी", "फफूंद"
    ],
    "Pest Management": [
        "pest", "insect", "caterpillar", "worm",
        "midge", "borer", "कीट", "इल्ली", "सुंडी", "दीमक"
    ],
    "Irrigation": [
        "irrigation", "watering", "water",
        "सिंचाई", "पानी"
    ],
    "Seed Management": [
        "seed", "variety", "sowing",
        "बीज", "किस्म", "बुवाई"
    ]
}


def detect_topic(query):

    query = query.lower()

    for topic, keywords in TOPICS.items():

        if any(contains_alias(query, word) for word in keywords):
            return topic

    return None


CATEGORY_TERMS = {
    "Nutrient Management": [
        "nutrient", "fertilizer", "fertiliser",
        "manure", "खाद", "उर्वरक"
    ],
    "Disease Management": [
        "disease", "fungus", "fungal", "blight",
        "blast", "rot", "रोग", "बीमारी", "plant protection"
    ],
    "Pest Management": [
        "pest", "insect", "caterpillar", "worm",
        "midge", "borer", "कीट", "इल्ली", "plant protection"
    ],
    "Irrigation": [
        "irrigation", "water", "सिंचाई", "पानी"
    ],
    "Seed Management": [
        "seed", "variety", "sowing", "बीज", "किस्म", "बुवाई"
    ]
}


def topic_matches(row, topic):

    if not topic:
        return True

    category = str(row["QueryType"]).lower()
    question = str(row["QueryText"]).lower()

    return any(
        term in category or term in question
        for term in CATEGORY_TERMS[topic]
    )


# ============================================================
# QUESTION OVERLAP
# ============================================================

STOP_WORDS = {
    "the", "is", "are", "a", "an", "in", "on",
    "for", "of", "to", "what", "which", "how",
    "should", "can", "do", "does", "and",
    "farmer", "asked", "query", "about"
}


def tokens(text):

    return {
        word for word in re.findall(r"[a-z]+", str(text).lower())
        if len(word) > 1 and word not in STOP_WORDS
    }


def overlap_score(question, source_question):

    q = tokens(question)
    s = tokens(source_question)

    if not q:
        return 0.0

    return len(q.intersection(s)) / len(q)


# ============================================================
# ANSWER RELEVANCE
# ============================================================

ANSWER_TERMS = {
    "Nutrient Management": [
        "fertilizer", "fertiliser", "urea", "dap", "npk",
        "potash", "nutrient", "manure", "nitrogen",
        "phosphorus", "potassium", "खाद", "उर्वरक", "यूरिया"
    ],
    "Disease Management": [
        "disease", "blight", "blast", "fungus",
        "fungal", "rot", "रोग", "बीमारी"
    ],
    "Pest Management": [
        "pest", "insect", "caterpillar", "worm",
        "borer", "midge", "कीट", "इल्ली"
    ],
    "Irrigation": [
        "irrigation", "water", "watering", "सिंचाई", "पानी"
    ],
    "Seed Management": [
        "seed", "variety", "sowing", "बीज", "किस्म", "बुवाई"
    ]
}


def answer_matches_topic(answer, topic):

    if not topic:
        return True

    answer = str(answer).lower()

    return any(
        term in answer
        for term in ANSWER_TERMS[topic]
    )


# ============================================================
# SAFETY FILTER
# ============================================================

RESTRICTED_TERMS = [
    "pesticide", "insecticide", "fungicide",
    "कीटनाशक", "फफूंदनाशक",
    "chlorpyrifos", "imidacloprid",
    "carbendazim", "mancozeb", "emamectin",
    "planofix", "streptocycline", "fipronil",
    "tricyclazole", "indoxacarb", "cartap",
    "spray", "spraying", "छिड़काव", "छिड़काव"
]



def unsafe_answer(answer, topic=None):

    answer = str(answer).lower()

    restricted_terms = [
        "pesticide", "insecticide", "fungicide",
        "कीटनाशक", "फफूंदनाशक",
        "chlorpyrifos", "imidacloprid",
        "carbendazim", "mancozeb", "emamectin",
        "planofix", "streptocycline", "fipronil",
        "tricyclazole", "indoxacarb", "cartap",
        "spray", "spraying", "छिड़काव", "छिड़काव"
    ]

    if any(term in answer for term in restricted_terms):
        return True

    # Do not give unverified numerical fertilizer doses.
    if topic == "Nutrient Management":

        dose_pattern = (
            r"\b\d+(?:\.\d+)?\s*"
            r"(?:kg|kgs|gram|grams|g|mg|litre|liter|"
            r"hectare|acre|quintal)\b"
            r"|किलोग्राम|प्रति एकड़|प्रति हेक्टेयर"
        )

        if re.search(dose_pattern, answer):
            return True

    return False



# ============================================================
# HUMAN SUPPORT
# ============================================================

def show_human_help():

    print("\n--------------------------------")
    print("मानव कृषि सहायता (Human Support)")
    print("Kisan Call Centre:", KCC_NUMBER)
    print("नजदीकी KVK से भी संपर्क करें।")
    print("--------------------------------")


def abstain(message):

    print("\nAgriSathi:", message)
    print("कृपया कृषि विशेषज्ञ से सलाह लें.")
    show_human_help()


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve(query, crop, topic):

    indices = [
        i for i in range(len(df))
        if crop_matches(df.iloc[i]["Crop"], crop)
    ]

    if not indices:
        return []

    if topic:
        indices = [
            i for i in indices
            if topic_matches(df.iloc[i], topic)
        ]

    if not indices:
        return []

    query_vector = create_embedding(query)

    scores = np.dot(embeddings[indices], query_vector)

    order = np.argsort(scores)[::-1][:TOP_K]

    results = []

    for pos in order:

        idx = indices[pos]
        row = df.iloc[idx]

        results.append({
            "row": row,
            "score": float(scores[pos]),
            "overlap": overlap_score(
                query, row["QueryText"]
            )
        })

    return results


# ============================================================
# MAIN QUESTION HANDLER
# ============================================================

def ask_agriculture(query):

    query = query.strip()

    if not query:
        return

    language = detect_language(query)

    print("\nQuestion Language:", language)

    if language == "Unsupported":
        abstain(
            "Filhaal is language ke liye verified answer support available nahi hai."
        )
        return

    if language == "Roman Hindi":
        abstain(
            "Roman Hindi query ko abhi reliably translate nahi kar pa rahe. "
            "Kripya Hindi ya English mein poochhein."
        )
        return

    crop = detect_crop(query)

    if not crop:
        abstain("फसल की पहचान स्पष्ट नहीं हुई।")
        return

    print("Detected Crop:", crop)

    if language == "Hindi":

        search_query = translate_text(
            query, "Hindi", "English"
        )

        if not search_query:
            abstain("Question translation nahi ho paya.")
            return

        print("English Search Query:", search_query)

    else:
        search_query = query

    topic = detect_topic(search_query)

    print("Detected Topic:", topic or "General")

    # A generic disease question needs clarification.
    specific_disease_terms = [
        "blight", "blast", "rot", "smut",
        "rust", "wilt", "leaf spot", "बदबू",
        "धब्बा"
    ]

    if (
        topic == "Disease Management"
        and not any(
            term in search_query.lower()
            for term in specific_disease_terms
        )
    ):
        abstain(
            "कृपया रोग का नाम या फसल में दिखाई देने वाले लक्षण बताएं।"
        )
        return

    results = retrieve(search_query, crop, topic)

    if not results:
        abstain("Matching crop aur topic source record nahi mila.")
        return

    print("\nTop retrieved records:")

    for result in results:
        print(
            "Similarity:", round(result["score"], 3),
            "| Overlap:", round(result["overlap"], 3),
            "| Category:", result["row"]["QueryType"]
        )

    selected = None

    for result in results:

        row = result["row"]
        answer = str(row["KccAns"]).strip()

        if result["score"] < MIN_SIMILARITY:
            continue

        if result["overlap"] < MIN_OVERLAP:
            continue

        if source_language(row) == "Unknown":
            continue

        if not answer_matches_topic(answer, topic):
            continue

        if unsafe_answer(answer):
            continue

        selected = result
        break

    if selected is None:
        abstain(
            "Reliable aur verified matching source nahi mila."
        )
        return

    row = selected["row"]
    answer = str(row["KccAns"]).strip()
    lang = source_language(row)

    if language == "Hindi" and lang == "English":

        final_answer = translate_text(
            answer, "English", "Hindi"
        )

    elif language == "English" and lang == "Hindi":

        final_answer = translate_text(
            answer, "Hindi", "English"
        )

    else:
        final_answer = answer

    if not final_answer:
        abstain("Answer translation available nahi hai.")
        return

    # Verify the final answer script after translation.
    expected_script = (
        "Devanagari" if language == "Hindi" else "Latin"
    )

    if dominant_script(final_answer) != expected_script:
        abstain("Final answer ki language verify nahi hui.")
        return

    if len(final_answer.split()) > 80:
        abstain("Answer 80-word limit se zyada hai.")
        return

    print("\nMatched Crop:", row["Crop"])
    print("Matched Category:", row["QueryType"])
    print("Source Language:", lang)
    print("Similarity:", round(selected["score"], 3))

    print("\nAgriSathi Answer:")
    print(final_answer)

    print("\nAnswer Language:", language)
    print("Source: KCC knowledge base")

    show_human_help()


# ============================================================
# TERMINAL
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("AGRISATHI AI - OFFLINE DEMO")
    print("Task 2 - Multilingual Agriculture Assistant")
    print("=" * 55)
    print("Verified records:", len(df))
    print("Type 'exit' to stop.")

    while True:

        query = input("\nFarmer question: ").strip()

        if query.lower() == "exit":
            print("AgriSathi stopped.")
            break

        if query:
            try:
                ask_agriculture(query)
            except Exception as error:
                print("\nError:", error)
                show_human_help()
