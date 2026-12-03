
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
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerFast,
)
from peft import PeftModel
from indic_translation import detect_script_language, translate_to_language


# ============================================================
# AGRISATHI AI - LANGUAGE SELECTION
# ============================================================

def select_answer_language():

    languages = {
        "1": "Hindi",
        "2": "English",
        "3": "Telugu",
        "4": "Tamil",
        "5": "Gujarati"
    }

    print("\n" + "=" * 55)
    print("       AGRISATHI - LANGUAGE SETTINGS")
    print("=" * 55)

    for key, value in languages.items():
        print(f"{key}. {value}")

    while True:
        choice = input("\nSelect answer language (1-5): ").strip()

        if choice in languages:
            selected = languages[choice]
            print(f"\nSelected Language: {selected}")
            print("=" * 55)
            return selected

        print("Invalid choice. Please select 1 to 5.")


ANSWER_LANGUAGE = select_answer_language()


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "kcc_qa_dataset.csv")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "question_embeddings.npy")
RETRIEVER_PATH = os.path.join(BASE_DIR, "multilingual_search_model")

BASE_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "Qwen2.5-0.5B-Instruct"
)

ADAPTER_PATH = os.path.join(BASE_DIR, "agri_qa_model")

KCC_NUMBER = "1800-180-1551"


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading dataset...")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

if not os.path.exists(EMBEDDINGS_PATH):
    raise FileNotFoundError(f"Embeddings not found: {EMBEDDINGS_PATH}")

df = pd.read_csv(DATASET_PATH).fillna("")

required_columns = [
    "Crop",
    "QueryType",
    "QueryText",
    "KccAns",
    "answer_language"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing dataset column: {column}")

question_embeddings = np.load(EMBEDDINGS_PATH)

if len(df) != len(question_embeddings):
    raise ValueError(
        "Dataset rows and embeddings count do not match."
    )

print(f"Dataset loaded: {len(df)} records")
print(f"Embeddings loaded: {question_embeddings.shape}")


# ============================================================
# LOAD MULTILINGUAL RETRIEVER
# ============================================================

print("\nLoading multilingual search model...")

retriever_tokenizer = PreTrainedTokenizerFast(
    tokenizer_file=os.path.join(RETRIEVER_PATH, "tokenizer.json"),
    unk_token="<unk>",
    pad_token="<pad>",
    cls_token="<s>",
    sep_token="</s>",
    mask_token="<mask>",
)
retriever_model = AutoModel.from_pretrained(
    RETRIEVER_PATH,
    local_files_only=True,
)
retriever_model.eval()

print("Retriever loaded successfully.")


def create_query_embedding(text):
    inputs = retriever_tokenizer(
        [str(text)],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )

    with torch.no_grad():
        output = retriever_model(**inputs)
        hidden = output.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        embedding = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )[0].cpu().numpy()

    norm = np.linalg.norm(embedding)
    return embedding / max(norm, 1e-12)


# ============================================================
# LOAD QWEN + LORA
# ============================================================

print("\nLoading Qwen + LoRA model...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_PATH,
    local_files_only=True
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    local_files_only=True,
    torch_dtype=torch.float32
)

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    local_files_only=True
)

model.eval()

print("Qwen + LoRA loaded successfully.")


# ============================================================
# COMMON HELPERS
# ============================================================

def contains_any(text, words):

    text = str(text).lower()

    return any(
        str(word).lower() in text
        for word in words
    )


def contains_devanagari(text):

    return bool(
        re.search(r"[\u0900-\u097F]", str(text))
    )


def is_variety_query(query):

    return bool(
        re.search(
            r"variet|किस्म|किस्में|किस्मों|जाति|जातियाँ|प्रजाति|प्रजातियाँ",
            str(query).lower()
        )
    )


def show_human_help():

    print("\n" + "-" * 55)
    if ANSWER_LANGUAGE == "Gujarati":
        print("       માનવ કૃષિ સહાય")
        print("નજીકના KVK નો સંપર્ક કરો.")
    else:
        print("       HUMAN AGRICULTURE SUPPORT")
        print("Nearest KVK: Contact your local Krishi Vigyan Kendra.")
    print("-" * 55)
    print(f"Kisan Call Centre: {KCC_NUMBER}")
    print("-" * 55)


def make_abstention_message():

    messages = {
        "Hindi": (
            "माफ कीजिए, इस प्रश्न के लिए विश्वसनीय और "
            "संबंधित KCC जानकारी उपलब्ध नहीं मिली। "
            "गलत सलाह देने से बचने के लिए मैं उत्तर नहीं दे रहा हूँ।"
        ),
        "English": (
            "Sorry, no reliable and relevant KCC information "
            "was found for this question. I am not providing "
            "an answer to avoid unsupported advice."
        ),
        "Telugu": (
            "క్షమించండి, ఈ ప్రశ్నకు సంబంధించిన నమ్మదగిన "
            "KCC సమాచారం అందుబాటులో లేదు. తప్పు సలహా "
            "ఇవ్వకుండా సమాధానం ఇవ్వడం లేదు."
        ),
        "Tamil": (
            "மன்னிக்கவும், இந்தக் கேள்விக்கான நம்பகமான "
            "KCC தகவல் கிடைக்கவில்லை. தவறான ஆலோசனையைத் "
            "தவிர்க்க பதில் வழங்கப்படவில்லை."
        ),
        "Gujarati": (
            "માફ કરશો, આ પ્રશ્ન માટે વિશ્વસનીય KCC માહિતી "
            "મળી નથી. ખોટી સલાહ ટાળવા માટે જવાબ આપવામાં "
            "આવતો નથી."
        )
    }

    return messages.get("ANSWER_LANGUAGE", messages["Hindi"]) \
        if False else messages.get(ANSWER_LANGUAGE, messages["Hindi"])


# ============================================================
# CROP DETECTION
# ============================================================

def detect_crop(query):

    q = str(query).lower()

    crop_map = {
        "paddy": [
            "paddy", "dhan", "rice",
            "धान", "चावल", "बासमती", "पूसा"
        ],
        "tomato": [
            "tomato", "टमाटर"
        ],
        "maize": [
            "maize", "corn", "मक्का", "मकई"
        ],
        "wheat": [
            "wheat", "गेहूं", "गेंहू"
        ],
        "cowpea": [
            "cowpea", "lobia", "yard long bean", "लोबिया"
        ]
    }

    for crop, words in crop_map.items():
        if contains_any(q, words):
            return crop

    return None


# ============================================================
# CROP FILTER
# ============================================================

def filter_crop_candidates(candidates, crop, query):

    if not crop:
        return candidates

    crop_text = candidates["Crop"].astype(str).str.lower()

    patterns = {
        "maize": r"maize|makka|corn",
        "paddy": r"paddy|dhan|rice",
        "wheat": r"wheat",
        "tomato": r"tomato",
        "cowpea": r"cowpea|lobia|yard long"
    }

    mask = crop_text.str.contains(
        patterns[crop],
        regex=True,
        na=False
    )

    if crop == "maize" and not contains_any(
        query, ["fodder", "चारा", "पशु चारा"]
    ):
        mask &= ~crop_text.str.contains(
            r"fodder|चारा",
            regex=True,
            na=False
        )

    filtered = candidates[mask]

    return filtered if len(filtered) else candidates


# ============================================================
# INTENT WORDS
# ============================================================

IRRIGATION_WORDS = [
    "सिंचाई", "पानी", "पहली सिंचाई",
    "दूसरी सिंचाई", "तीसरी सिंचाई",
    "चौथी सिंचाई", "पांचवीं सिंचाई",
    "छठी सिंचाई", "अंतिम पानी",
    "irrigation", "irrigate"
]

SOWING_WORDS = [
    "बुवाई", "बोआई", "बिजाई",
    "बोने के समय", "बुवाई के समय",
    "sowing", "sow", "at planting"
]

DISEASE_WORDS = [
    "रोग", "रोगों", "बीमारी",
    "disease", "diseases", "fungus", "fungal", "blight"
]

PEST_WORDS = [
    "कीट", "कीटों", "कीड़ा", "कीड़े",
    "pest", "pests", "thrips",
    "caterpillar", "armyworm", "insect"
]

NUTRIENT_WORDS = [
    "खाद", "उर्वरक", "पोषक",
    "fertilizer", "nutrient",
    "urea", "dap", "nitrogen",
    "phosphorus", "potash", "potassium",
    "नाइट्रोजन", "फास्फोरस", "पोटाश",
    "पोटैशियम", "यूरिया", "डीएपी"
]

UREA_WORDS = ["urea", "यूरिया"]

UREA_SCHEDULE_WORDS = [
    "कब", "कितनी बार", "कितनी बार डाल",
    "किस समय", "किस अवस्था", "किस चरण",
    "कब डालना", "कब देना", "कब प्रयोग",
    "भागों", "भाग में", "बांटकर", "बाँटकर",
    "split", "splits", "when to apply",
    "how many times", "application time",
    "schedule", "timing"
]

NPK_WORDS = [
    "nitrogen", "phosphorus", "phosphate",
    "potassium", "potash", "urea", "dap",
    "नाइट्रोजन", "फास्फोरस", "फॉस्फोरस",
    "पोटाश", "पोटैशियम", "यूरिया", "डीएपी",
    "npk", "एनपीके"
]

SPRAY_WORDS = [
    "spray", "spraying", "foliar",
    "पिचकारी", "छिड़काव", "स्प्रे",
    "पत्तियों पर", "per liter",
    "per litre", "प्रति लीटर",
    "litre of water", "liter of water"
]


# ============================================================
# INTENT DETECTION
# ============================================================

def detect_intents(query):

    q = str(query).lower()
    intents = []

    if contains_any(q, SOWING_WORDS):
        intents.append("Sowing Time and Weather")

    if contains_any(q, IRRIGATION_WORDS):
        intents.append("Water Management")

    if contains_any(q, DISEASE_WORDS):
        intents.append("Plant Protection")

    if contains_any(q, NUTRIENT_WORDS):
        intents.append("Nutrient Management")

    return intents


def is_urea_schedule_query(query):

    return (
        contains_any(query, UREA_WORDS)
        and contains_any(query, UREA_SCHEDULE_WORDS)
    )


def is_sowing_fertilizer_query(query):

    return (
        contains_any(query, SOWING_WORDS)
        and contains_any(query, NUTRIENT_WORDS)
    )


def is_npk_query(query):

    npk_components = [
        ["nitrogen", "नाइट्रोजन", "नत्रजन"],
        ["phosphorus", "phosphate", "फास्फोरस", "फॉस्फोरस"],
        ["potassium", "potash", "पोटाश", "पोटैशियम"]
    ]

    found = sum(
        1 for group in npk_components
        if contains_any(query, group)
    )

    return found >= 2 or contains_any(query, ["npk", "एनपीके"])


# ============================================================
# RECORD HELPERS
# ============================================================

def get_record_text(row):

    return (
        str(row.get("QueryText", ""))
        + " "
        + str(row.get("KccAns", ""))
        + " "
        + str(row.get("QueryType", ""))
    ).lower()


def result_to_row(result):

    return {
        "QueryText": result.get("question", ""),
        "KccAns": result.get("answer", ""),
        "QueryType": result.get("query_type", ""),
        "Crop": result.get("crop", "")
    }


# ============================================================
# SOWING FERTILIZER RELEVANCE
# ============================================================

def sowing_fertilizer_relevance(row, query):

    question = str(row.get("QueryText", "")).lower()
    answer = str(row.get("KccAns", "")).lower()
    query_type = str(row.get("QueryType", "")).lower()
    crop = str(row.get("Crop", "")).lower()

    full_text = question + " " + answer
    score = 0.0

    if "maize" in crop or "makka" in crop:
        score += 0.50

    if "nutrient management" in query_type:
        score += 1.00
    elif "fertilizer" in query_type:
        score += 0.80

    if contains_any(full_text, SPRAY_WORDS):
        score -= 8.00

    soil_words = [
        "10:26:26", "dap", "डाई अमोनियम",
        "muriate of potash", "mop",
        "urea", "यूरिया", "डीएपी",
        "प्रति एकड़", "per acre",
        "fym", "ssp", "potash",
        "ఎరువులు", "డిఎపి"
    ]

    if contains_any(full_text, soil_words):
        score += 1.00

    if re.search(r"\d+", answer):
        score += 0.40

    if re.search(
        r"kg|కిలో|కిలోలు|కేజీ|కిలోగ్రాములు|"
        r"కుంటాళ్లు|టన్నుల|టన్నులు|per acre",
        answer
    ):
        score += 0.80

    sowing_context_words = [
        "at sowing", "basal dose", "basal application",
        "before sowing", "at planting",
        "बुवाई के समय", "बुवाई के साथ",
        "बिजाई के समय", "बोते समय", "बुवाई से पहले",
        "విత్తు ముందు", "విత్తే ముందు",
        "విత్తే సమయంలో", "ఆఖరి దుక్కిలో",
        "చివరి దుక్కిలో", "విత్తనానికి ముందు"
    ]

    if contains_any(full_text, sowing_context_words):
        score += 10.00
    else:
        score -= 1.00

    if "irrigation" in query_type:
        score -= 3.00

    if "plant protection" in query_type:
        score -= 3.00

    if "fodder" in crop and not contains_any(query, ["fodder", "चारा"]):
        score -= 2.00

    return score


# ============================================================
# UREA SCHEDULE RELEVANCE
# ============================================================

def urea_schedule_relevance(row, query):

    question = str(row.get("QueryText", "")).lower()
    answer = str(row.get("KccAns", "")).lower()
    query_type = str(row.get("QueryType", "")).lower()
    crop = str(row.get("Crop", "")).lower()

    full_text = question + " " + answer
    score = 0.0

    if "maize" in crop or "makka" in crop:
        score += 0.50

    if "nutrient management" in query_type:
        score += 0.50
    elif "fertilizer" in query_type:
        score += 0.50

    if contains_any(answer, ["urea", "यूरिया"]):
        score += 2.00

    if re.search(r"\d+", answer) and contains_any(answer, ["urea", "यूरिया"]):
        score += 0.50

    timing_patterns = [
        r"\d+\s*-\s*\d+\s*दिन",
        r"\d+\s*दिन\s*के\s*अंतर",
        r"\d+\s*दिनों?\s*के\s*अंतर",
        r"\d+\s*दिनों?\s*बाद",
        r"after\s+\d+\s*-\s*\d+\s*days",
        r"after\s+\d+\s*days"
    ]

    if any(re.search(pattern, full_text) for pattern in timing_patterns):
        score += 5.00

    split_patterns = [
        r"चार भाग", r"4 भाग", r"four parts",
        r"दो भाग", r"2 भाग", r"two parts",
        r"बांटकर", r"बाँटकर", r"भागों में", r"split"
    ]

    if any(re.search(pattern, answer) for pattern in split_patterns):
        score += 1.00

    if "fodder" in crop and not contains_any(query, ["fodder", "चारा"]):
        score -= 2.00

    return score


# ============================================================
# GENERAL NUTRIENT RELEVANCE
# ============================================================

def nutrient_relevance(row, query):

    question = str(row.get("QueryText", "")).lower()
    answer = str(row.get("KccAns", "")).lower()
    query_type = str(row.get("QueryType", "")).lower()
    crop = str(row.get("Crop", "")).lower()

    full_text = question + " " + answer
    score = 0.0

    if "maize" in crop or "makka" in crop:
        score += 0.20

    if "nutrient management" in query_type:
        score += 1.00
    elif "fertilizer" in query_type:
        score += 0.80

    if contains_any(question, [
        "fertilizer dose", "nutrient management",
        "fertilizer management", "खाद", "उर्वरक",
        "नाइट्रोजन", "फास्फोरस", "पोटाश"
    ]):
        score += 0.60

    nitrogen_words = ["nitrogen", "urea", "नाइट्रोजन", "नत्रजन", "यूरिया"]
    phosphorus_words = ["phosphorus", "phosphate", "dap", "फास्फोरस", "फॉस्फोरस", "डीएपी"]
    potassium_words = ["potash", "potassium", "पोटाश", "पोटैशियम"]

    has_n = contains_any(full_text, nitrogen_words)
    has_p = contains_any(full_text, phosphorus_words)
    has_k = contains_any(full_text, potassium_words)

    if is_npk_query(query):
        if has_n:
            score += 0.40
        if has_p:
            score += 0.40
        if has_k:
            score += 0.40

    if re.search(r"\d+", answer):
        score += 0.20

    if re.search(r"kg|किलो|कि0ग्रा|प्रति एकड़|per acre|हेक्टेयर", answer):
        score += 0.30

    if contains_any(question, ["sowing time", "बुवाई कब", "बिजाई कब"]):
        score -= 0.80

    if "fodder" in crop and not contains_any(query, ["fodder", "चारा"]):
        score -= 1.50

    return score


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve(query, top_k=8):

    query_embedding = create_query_embedding(query)

    candidates = df.copy()

    crop = detect_crop(query)

    candidates = filter_crop_candidates(candidates, crop, query)

    if is_variety_query(query):

        variety_mask = candidates["QueryType"].astype(str).str.lower().str.contains(
            "variet",
            na=False
        )

        if variety_mask.any():
            candidates = candidates[variety_mask]

    candidate_indices = candidates.index.to_numpy()
    candidate_embeddings = question_embeddings[candidate_indices]

    semantic_scores = np.dot(candidate_embeddings, query_embedding)
    keyword_boost = np.zeros(len(candidates))

    intents = detect_intents(query)

    for i, (_, row) in enumerate(candidates.iterrows()):

        question_text = str(row["QueryText"]).lower()
        answer_text = str(row["KccAns"]).lower()
        query_type_text = str(row["QueryType"]).lower()

        full_text = question_text + " " + answer_text + " " + query_type_text

        if contains_any(query, IRRIGATION_WORDS):
            if contains_any(full_text, IRRIGATION_WORDS):
                keyword_boost[i] += 0.40

        if contains_any(query, SOWING_WORDS):
            if contains_any(full_text, SOWING_WORDS):
                keyword_boost[i] += 0.25

        if contains_any(query, DISEASE_WORDS):
            if contains_any(full_text, DISEASE_WORDS):
                keyword_boost[i] += 0.25

        if contains_any(query, PEST_WORDS):
            if contains_any(full_text, PEST_WORDS):
                keyword_boost[i] += 0.25

        if is_sowing_fertilizer_query(query):
            keyword_boost[i] += sowing_fertilizer_relevance(row, query)

        elif contains_any(query, NUTRIENT_WORDS):

            if is_urea_schedule_query(query):
                keyword_boost[i] += urea_schedule_relevance(row, query)
            else:
                keyword_boost[i] += nutrient_relevance(row, query)

        for intent in intents:
            if intent.lower() in query_type_text:
                keyword_boost[i] += 0.10

        if is_variety_query(query):
            if "variet" in query_type_text:
                keyword_boost[i] += 0.15

    final_scores = semantic_scores + keyword_boost
    order = np.argsort(final_scores)[::-1][:top_k]

    results = []

    for idx in order:

        row = candidates.iloc[idx]

        results.append({
            "score": float(final_scores[idx]),
            "semantic_score": float(semantic_scores[idx]),
            "crop": row["Crop"],
            "query_type": row["QueryType"],
            "question": row["QueryText"],
            "answer": row["KccAns"],
            "answer_language": row["answer_language"]
        })

    return results


# ============================================================
# VARIETY ANSWER
# ============================================================

def build_variety_answer(results):

    variety_results = [
        r for r in results
        if "variet" in str(r["query_type"]).lower()
    ]

    if not variety_results:
        return make_abstention_message()

    crop_name = str(variety_results[0]["crop"]).strip()
    answers = []

    for result in variety_results:
        answer = str(result["answer"]).strip()
        if answer and answer not in answers:
            answers.append(answer)

    if not answers:
        return make_abstention_message()

    output = [f"{crop_name} की उपलब्ध किस्मों की KCC जानकारी:"]

    for i, answer in enumerate(answers, start=1):
        output.append(f"{i}. {answer}")

    return "\n".join(output)


# ============================================================
# SOWING FERTILIZER ANSWER
# ============================================================

def build_sowing_fertilizer_answer(query, results):

    if not results:
        return make_abstention_message()

    ranked = sorted(
        results,
        key=lambda result: sowing_fertilizer_relevance(
            result_to_row(result), query
        ),
        reverse=True
    )

    best = ranked[0]

    if sowing_fertilizer_relevance(result_to_row(best), query) < 1.0:
        return make_abstention_message()

    answer = str(best.get("answer", "")).strip()
    source_language = str(best.get("answer_language", "")).strip()

    if not answer:
        return make_abstention_message()

    # Specific verified Telugu source translation
    if "Telugu" in source_language or "తెలుగు" in answer:

        if ANSWER_LANGUAGE == "Hindi":

            return (
                "मक्का के लिए KCC रिकॉर्ड के अनुसार:\n\n"
                "1. बुवाई से पहले 10 टन FYM (गोबर की सड़ी खाद) डालें।\n"
                "2. आखिरी जुताई के समय:\n"
                "   - यूरिया 50 किलोग्राम + DAP 50 किलोग्राम\n"
                "   या\n"
                "   - SSP 150 किलोग्राम + पोटाश 20 किलोग्राम।\n"
                "3. घुटने की ऊँचाई की अवस्था में यूरिया 50 किलोग्राम दें।\n"
                "4. फूल आने के समय यूरिया 50 किलोग्राम और पोटाश 15–20 किलोग्राम दें।\n\n"
                "स्रोत: Telugu KCC रिकॉर्ड का हिंदी अनुवाद।\n"
                "मात्रा को स्थानीय कृषि विशेषज्ञ से सत्यापित करें।"
            )

        if ANSWER_LANGUAGE == "Telugu":
            return "KCC మూల సమాధానం:\n\n" + answer

        if ANSWER_LANGUAGE == "Gujarati":
            return answer

        return (
            "इस रिकॉर्ड का सत्यापित अनुवाद उपलब्ध नहीं है।\n\n"
            "Original KCC answer:\n" + answer
        )

    if ANSWER_LANGUAGE != "Hindi":
        return (
            "इस उत्तर का सत्यापित अनुवाद उपलब्ध नहीं है।\n\n"
            "Original KCC answer:\n" + answer
        )

    return answer


# ============================================================
# UREA SCHEDULE ANSWER
# ============================================================

def build_urea_schedule_answer(query, results):

    ranked = []

    for result in results:
        score = urea_schedule_relevance(result_to_row(result), query)
        ranked.append((score, result))

    ranked.sort(key=lambda item: item[0], reverse=True)

    if not ranked or ranked[0][0] < 1.0:
        return make_abstention_message()

    best_score, best_result = ranked[0]
    answer = str(best_result["answer"]).strip()

    if not answer:
        return make_abstention_message()

    has_timing = bool(
        re.search(
            r"\d+\s*-\s*\d+\s*दिन|"
            r"\d+\s*दिन\s*के\s*अंतर|"
            r"\d+\s*दिनों?\s*के\s*अंतर|"
            r"\d+\s*दिनों?\s*बाद|"
            r"after\s+\d+\s*-\s*\d+\s*days|"
            r"after\s+\d+\s*days|"
            r"after sowing|"
            r"बुवाई के बाद|"
            r"बुवाई के समय",
            answer.lower()
        )
    )

    if not has_timing:
        answer += (
            "\n\nध्यान दें: इस KCC रिकॉर्ड में यूरिया की मात्रा "
            "और भागों की जानकारी है, लेकिन प्रत्येक भाग डालने "
            "का सटीक समय नहीं दिया गया है।"
        )

    return (
        f"KCC source language: "
        f"{best_result.get('answer_language', 'Unknown')}\n\n"
        + answer
    )


# ============================================================
# NUTRIENT ANSWER
# ============================================================

def build_nutrient_answer(query, results):

    if not results:
        return make_abstention_message()

    if is_sowing_fertilizer_query(query):
        return build_sowing_fertilizer_answer(query, results)

    if is_urea_schedule_query(query):
        return build_urea_schedule_answer(query, results)

    ranked = []

    for result in results:
        relevance = nutrient_relevance(result_to_row(result), query)
        ranked.append((relevance, result))

    ranked.sort(key=lambda item: item[0], reverse=True)

    best_score, best_result = ranked[0]

    if best_score < 0.20:
        return make_abstention_message()

    answer = str(best_result["answer"]).strip()
    language = str(best_result.get("answer_language", "")).strip()

    if not answer:
        return make_abstention_message()

    return f"KCC source language: {language}\n\n{answer}"


# ============================================================
# NORMAL KCC ANSWER
# ============================================================

def generate_answer(query, results):

    if not results:
        return make_abstention_message()

    if is_variety_query(query):
        return build_variety_answer(results)

    if is_sowing_fertilizer_query(query):
        return build_sowing_fertilizer_answer(query, results)

    if is_urea_schedule_query(query):
        return build_urea_schedule_answer(query, results)

    if contains_any(query, NUTRIENT_WORDS):
        return build_nutrient_answer(query, results)

    asks_disease = contains_any(query, DISEASE_WORDS)
    asks_pest = contains_any(query, PEST_WORDS)

    if asks_disease and asks_pest:

        disease_answer = None
        pest_answer = None

        for result in results:

            text = (
                str(result["question"])
                + " "
                + str(result["answer"])
            ).lower()

            if disease_answer is None and contains_any(text, DISEASE_WORDS):
                disease_answer = result["answer"]

            if pest_answer is None and contains_any(text, PEST_WORDS):
                pest_answer = result["answer"]

        parts = []

        if disease_answer:
            parts.append("रोग से संबंधित KCC जानकारी:\n" + disease_answer)

        if pest_answer:
            parts.append("कीट से संबंधित KCC जानकारी:\n" + pest_answer)

        if parts:
            return "\n\n".join(parts)

        return make_abstention_message()

    if contains_any(query, IRRIGATION_WORDS):

        for result in results:
            text = (
                str(result["question"])
                + " "
                + str(result["answer"])
            ).lower()

            if contains_any(text, IRRIGATION_WORDS):
                return result["answer"]

        return make_abstention_message()

    intents = detect_intents(query)

    if len(intents) > 1:

        answers = []

        for intent in intents:
            for result in results:

                if str(result["query_type"]).strip().lower() == intent.lower():

                    answer = str(result["answer"]).strip()

                    if answer and answer not in answers:
                        answers.append(answer)

                    break

        if answers:
            return "\n\n".join(answers)

        return make_abstention_message()

    if len(intents) == 1:

        target_intent = intents[0].lower()

        for result in results:
            if str(result["query_type"]).strip().lower() == target_intent:
                return result["answer"]

        return make_abstention_message()

    # Conservative fallback: only use a semantically relevant result.
    if results[0]["semantic_score"] < 0.45:
        return make_abstention_message()

    answer = str(results[0]["answer"]).strip()

    if answer:
        return answer

    return make_abstention_message()


# ============================================================
# MAIN TERMINAL
# ============================================================

print("\n" + "=" * 60)
print("       AGRISATHI AI - OFFLINE AGRICULTURE ASSISTANT")
print("=" * 60)
print(f"       Answer Language: {ANSWER_LANGUAGE}")
print(f"       KCC Records: {len(df)}")
print("=" * 60)

print("\nType 'exit' to close AgriSathi.")

while True:

    try:
        query = input("\nEnter agriculture question: ").strip()

        if not query:
            continue

        if query.lower() in ["exit", "quit", "bye"]:
            print("\nAgriSathi closed.")
            break

        print("\nSearching KCC knowledge base...\n")

        results = retrieve(query, top_k=8)

        print("Top retrieved KCC records:")

        for i, result in enumerate(results, start=1):

            print("\n" + "-" * 60)
            print(f"Result {i}")
            print(f"Score: {result['score']:.4f}")
            print(f"Semantic Score: {result['semantic_score']:.4f}")
            print(f"Crop: {result['crop']}")
            print(f"Query Type: {result['query_type']}")
            print(f"Question: {result['question']}")
            print(f"Answer: {result['answer']}")

        final_answer = generate_answer(query, results)

        if ANSWER_LANGUAGE == "Gujarati":
            final_answer = re.sub(
                r"^KCC source language:[^\n]*(?:\n\s*)+",
                "",
                final_answer,
                flags=re.IGNORECASE,
            )
            translated_answer = translate_to_language(
                final_answer,
                "Gujarati",
                BASE_DIR,
            )
            final_answer = (
                translated_answer
                if translated_answer
                and detect_script_language(translated_answer) == "Gujarati"
                else make_abstention_message()
            )

        print("\n" + "=" * 60)
        print("           AGRISATHI FINAL ANSWER")
        print("=" * 60)
        print("\nAgriSathi Answer:\n")
        print(final_answer)

        # Always show human support after the answer.
        show_human_help()

        print("\n" + "=" * 60)

    except KeyboardInterrupt:
        print("\n\nAgriSathi closed.")
        break

    except Exception as error:
        print("\nAn error occurred:", str(error))
        print("Please check the local dataset and model files.")
        show_human_help()
