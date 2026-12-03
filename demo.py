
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
    PreTrainedTokenizerFast
)
from indic_translation import translate_text as translate_indic_text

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

    # Gujarati answers in the verified knowledge base.
    if "gujarati" in label and script == "Gujarati":
        return "Gujarati"

    # Fall back to detected script when the dataset label is more specific.
    if script == "Gujarati":
        return "Gujarati"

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


def translate_text(text, source, target):
    result = translate_indic_text(text, source, target, BASE)

    print("\nTRANSLATION DEBUG")
    print("Source:", source)
    print("Target:", target)
    print("Input:", text)
    print("Output:", result)
    print("Output Script:", dominant_script(result))

    return result if result else None



# ============================================================
# CROP ALIASES
# ============================================================

CROP_ALIASES = {
    "Maize (Makka)": [
        "maize", "corn", "makka", "मक्का", "मकई", "મકાઈ", "મકાઇ"
    ],
    "Paddy (Dhan)": [
        "paddy", "rice", "dhan", "धान", "चावल", "ડાંગર", "ધાન", "ચોખા"
    ],
    "Wheat": ["wheat", "gehun", "गेहूं", "गेहूँ", "ઘઉં"],
    "Mustard": ["mustard", "musterd", "sarson", "toria", "सरसों", "સરસવ"],
    "Cotton (Kapas)": ["cotton", "kapas", "कपास"],
    "Potato": ["potato", "aloo", "आलू", "બટાકા"],
    "Tomato": ["tomato", "tamatar", "टमाटर", "ટમેટા"],
    "Bengal Gram": [
        "chickpea", "chick pea", "chana", "bengal gram", "चना", "ચણા"
    ],
    "Groundnut": [
        "groundnut", "ground nut", "peanut", "moongphali",
        "मूंगफली", "મગફળી"
    ],
    "Black Gram": [
        "black gram", "urd bean", "urad bean", "urdbeen", "blackgram",
        "urad", "urd", "उड़द", "અડદ"
    ],
    "Soybean": ["soybean", "soyabean", "soya", "सोयाबीन", "સોયાબીન"],
    "Brinjal": ["brinjal", "eggplant", "baingan", "बैंगन", "રીંગણ"],
    "Cucumber": ["cucumber", "kheera", "खीरा"],
    "Chillies": ["chillies", "chilli", "chili", "mirch", "मिर्च", "મરચાં", "મરચી"],
    "Mango": ["mango", "aam", "आम", "કેરી"],
    "Onion": ["onion", "pyaz", "प्याज", "ડુંગળી"],
    "Sugarcane": ["sugarcane", "ganna", "गन्ना", "શેરડી"],
    "Green Gram": ["green gram", "moong bean", "moong", "मूंग", "મગ"],
    "Jatropha": ["jatropha", "ratanjot", "रतनजोत"],
    "Bitter Gourd": ["bitter gourd", "karela", "करेला", "કારેલા"],
    "Bhindi": ["bhindi", "okra", "ladysfinger", "भिंडी", "ભીંડા"],
    "Carrot": ["carrot", "गाजर"],
    "Ash Gourd (Petha)": ["ash gourd", "petha", "पेठा"],
    "Castor": ["castor", "arandi", "rendi", "re hri", "अरंडी", "રાઈડો"],
    "Ber": ["ber", "jujube", "बेर"],
    "Pea (Vegetable)": ["pea", "peas", "matar", "मटर"],
    "Pepper": ["pepper"],
    "Cumin": ["cumin", "jeera", "જીરું", "જીરુ"],
    "Fresh Water": ["fresh water", "pond water"],
    "Pigeon pea": ["pigeon pea", "arhar", "tur", "तूर", "अरहर"],
    "Pumpkin": ["pumpkin", "कद्दू"],
    "Guar": ["guar", "cluster bean", "ग्वार"],
    "Lucerne (Alfalfa)": ["lucerne", "alfalfa", "बरसीम"],
    "Anjan Grass": ["anjan grass", "anjan"],
    "Chrysanthemum": ["chrysanthemum", "गुलदाउदी"],
    "Apple": ["apple", "सेब"],
    "Coriander": ["coriander", "dhania", "धनिया"],
    "Bottle Gourd": ["bottle gourd", "lauki", "लौकी"],
    "Banana": ["banana", "केला"],
    "Sweet Potato": ["sweet potato", "शकरकंद"],
}


def contains_alias(text, alias):

    text = str(text).lower()
    alias = str(alias).lower()

    # Indic scripts do not use ASCII word boundaries reliably.
    if re.search(r"[\u0900-\u097F\u0A80-\u0AFF\u0B80-\u0BFF\u0C00-\u0C7F]", alias):
        return alias in text

    pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"
    return bool(re.search(pattern, text))


def detect_crop(query):

    matches = []

    for crop, aliases in CROP_ALIASES.items():
        matches.extend(
            (len(alias), crop)
            for alias in aliases
            if contains_alias(query, alias)
        )

    if len(matches) != 1:
        if not matches:
            return None
        longest = max(length for length, _ in matches)
        best_crops = {crop for length, crop in matches if length == longest}
        if len(best_crops) != 1:
            return None
        return best_crops.pop()

    return matches[0][1]


def crop_matches(row_crop, detected_crop):

    value = str(row_crop).lower()

    if value in ["others", "nan", ""]:
        return False

    if contains_alias(value, detected_crop.lower()):
        return True

    if detected_crop == "Pea (Vegetable)" and not value.startswith("pea"):
        return False
    if detected_crop == "Sweet Potato" and not value.startswith("sweet potato"):
        return False

    return any(
        contains_alias(value, alias)
        for alias in CROP_ALIASES[detected_crop]
    )


# ============================================================
# QUESTION LANGUAGE
# ============================================================

def detect_language(query):

    # Gujarati native script
    if re.search(r"[\u0A80-\u0AFF]", query):
        return "Gujarati"

    # Tamil/Telugu remain unsupported for this 4-form test target.
    if re.search(r"[\u0B80-\u0BFF]", query):
        return "Unsupported"

    if re.search(r"[\u0C00-\u0C7F]", query):
        return "Unsupported"

    if re.search(r"[\u0900-\u097F]", query):
        return "Hindi"

    roman_hindi = {
        "mein", "me", "kaise", "kya", "hai", "hain",
        "khad", "khaad", "fasal", "rog", "pani", "paanee",
        "beej", "kism", "buvai", "boai", "sinchai", "sinchaai",
        "sinchayi", "kaun", "kab", "kitna", "kitni", "batao",
        "karo", "karna", "ke", "me", "mein"
    }

    words = set(re.findall(r"[a-z]+", query.lower()))

    if len(words.intersection(roman_hindi)) >= 2:
        return "Roman Hindi"

    return "English"


# ============================================================
# TOPIC DETECTION
# ============================================================

TOPICS = {
    "Government Schemes": [
        "scheme", "yojana", "subsidy", "insurance", "pm kisan",
        "pm-kisan", "pmfby", "crop insurance", "e kyc", "ekyc",
        "helpline", "government purchase", "grant",
        "financial assistance", "किसान सम्मान", "योजना",
        "सब्सिडी", "बीमा",
        "યોજના", "સબસિડી", "વીમા"
    ],
    "Credit": [
        "credit", "loan", "kcc", "kisan credit card", "waiver",
        "ऋण", "किसान क्रेडिट कार्ड", "કિસાન ક્રેડિટ કાર્ડ"
    ],
    "Market Information": [
        "market price", "market rate", "mandi", "price detail",
        "market information", "भाव", "मंडी", "બજાર ભાવ", "માર્કેટ"
    ],
    "Soil Testing": [
        "soil test", "soil testing", "soil sample", "soil health",
        "मिट्टी जांच", "मिट्टी की जांच", "मृदा परीक्षण",
        "જમીન પરીક્ષણ", "માટી પરીક્ષણ", "mitti jaanch"
    ],
    "Weather": [
        "weather", "forecast", "rainfall", "temperature",
        "mausam", "मौसम", "बारिश", "હવામાન", "વરસાદ"
    ],
    "Weed Management": [
        "weed", "weeds", "herbicide", "bispyribac", "खरपतवार",
        "नींदण", "નીંદણ", "નિંદામણ"
    ],
    "Tank Management": [
        "pond", "tank", "reservoir", "fish pond", "तालाब",
        "तलाब", "તળાવ"
    ],
    "Water Management": [
        "water management", "micro irrigation",
        "water management, micro irrigation", "जल प्रबंधन",
        "પાણીનું સંચાલન"
    ],
    "Nursery Management": [
        "nursery", "seedling", "पौधशाला", "नर्सरी", "રોપા",
        "નર્સરી"
    ],
    "Contact Information": [
        "contact", "phone number", "toll free", "helpline",
        "customer care", "संपर्क नंबर", "टोल फ्री नंबर",
        "સંપર્ક નંબર"
    ],
    "Azolla Management": ["azolla"],
    "Nutrient Management": [
        "fertilizer", "fertiliser", "nutrient", "manure",
        "19:19:19", "npk", "flower drop", "flower shedding",
        "grain size", "grain filling", "shining",
        "खाद", "उर्वरक", "khad", "khaad",
        "ખાતર", "પોષક", "પોષણ"
    ],
    "Irrigation": [
        "irrigation", "irrigate", "watering", "water",
        "manage irrigation",
        "sinchai", "sinchaai", "sinchayi", "pani",
        "सिंचाई", "पानी",
        "સિંચાઈ", "સિંચાઇ", "પાણી", "પાણીનું", "સંચાલન"
    ],
    "Seed Management": [
        "seed", "variety", "varieties", "sowing", "seed treatment",
        "beej", "kism", "buvai", "boai",
        "बीज", "किस्म", "बुवाई",
        "બીજ", "વાવણી", "જાત"
    ],
    "Disease Management": [
        "disease", "fungus", "fungal", "blight", "blast", "rot",
        "rust", "wilt", "spot", "gummosis", "dieback", "रोग",
        "बीमारी", "फफूंद",
        "રોગ", "બીમારી", "ફૂગ"
    ],
    "Pest Management": [
        "pest", "insect", "caterpillar", "worm", "midge", "borer",
        "hopper", "sucking", "termite", "कीट", "इल्ली", "सुंडी",
        "दीमक", "જીવાત", "કીટ"
    ],
    "Plant Protection": [
        "plant protection", "crop protection", "control measure",
        "कीट नियंत्रण", "રોગ નિયંત્રણ"
    ],
    "Cultural Practices": [
        "cultural practices", "cultivation", "crop management",
        "planting", "growth", "azolla", "खेती", "પાકની ખેતી"
    ],
    "Animal Management": [
        "poultry", "animal husbandry", "cattle shed", "livestock",
        "मुर्गी", "पशुपालन", "પશુપાલન"
    ],
}


def detect_topic(query):

    query = query.lower()

    for topic, keywords in TOPICS.items():

        if any(contains_alias(query, word) for word in keywords):
            return topic

    return None


CATEGORY_TERMS = {
    "Government Schemes": [
        "government schemes", "crop insurance", "scheme", "subsidy",
        "yojana", "pm kisan", "pm-kisan"
    ],
    "Credit": ["credit", "government schemes", "kisan credit card"],
    "Market Information": ["market information", "market", "mandi"],
    "Soil Testing": ["soil testing", "soil health card", "soil test"],
    "Weather": ["weather", "sowing time and weather"],
    "Weed Management": ["weed management"],
    "Nursery Management": [
        "nursery management", "cultural practices",
        "vegetative propagation and tissue culture"
    ],
    "Contact Information": [
        "credit", "government schemes", "seeds and planting material",
        "seeds", "fertilizer use and availability"
    ],
    "Azolla Management": ["azolla"],
    "Nutrient Management": [
        "nutrient", "fertilizer", "fertiliser", "manure",
        "fertilizer use and availability", "खाद", "उर्वरक", "ખાતર", "પોષક"
    ],
    "Disease Management": [
        "disease", "fungus", "fungal", "blight",
        "blast", "rot", "रोग", "बीमारी", "રોગ", "બીમારી",
        "plant protection"
    ],
    "Pest Management": [
        "pest", "insect", "caterpillar", "worm",
        "midge", "borer", "कीट", "इल्ली", "જીવાત", "કીટ",
        "plant protection", "termite", "hopper", "sucking"
    ],
    "Plant Protection": ["plant protection", "disease management"],
    "Irrigation": [
        "irrigation", "irrigate", "water", "watering",
        "sinchai", "sinchaai", "sinchayi", "pani",
        "सिंचाई", "पानी",
        "સિંચાઈ", "સિંચાઇ", "પાણી", "સંચાલન"
    ],
    "Seed Management": [
        "seed", "variety", "sowing",
        "beej", "kism", "buvai", "boai",
        "बीज", "किस्म", "बुवाई",
        "બીજ", "વાવણી", "જાત", "seeds and planting material",
        "varieties", "cultural practices"
    ],
    "Cultural Practices": [
        "cultural practices", "field preparation", "cultivation"
    ],
    "Water Management": [
        "water management", "water management, micro irrigation",
        "tank, pond and reservoir management"
    ],
    "Tank Management": ["tank, pond and reservoir management"],
    "Animal Management": [
        "cattle shed planning and management", "animal production"
    ]
}


def topic_matches(row, topic):

    if not topic:
        return True

    category = str(row["QueryType"]).lower()
    question = str(row["QueryText"]).lower()

    return any(
        contains_alias(category, term) or contains_alias(question, term)
        for term in CATEGORY_TERMS[topic]
    )


CROP_AGNOSTIC_TOPICS = {
    "Government Schemes", "Credit", "Market Information",
    "Soil Testing", "Weather", "Contact Information",
    "Animal Management", "Tank Management", "Azolla Management"
}

GLOBAL_TOPICS = {
    "Government Schemes", "Credit", "Market Information",
    "Soil Testing", "Weather", "Contact Information",
    "Azolla Management"
}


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

    text = str(text).lower()

    # Keep Latin/Roman words plus Indic-script words.
    words = re.findall(
        r"[a-z]+|[\u0900-\u097F]+|[\u0A80-\u0AFF]+|[\u0B80-\u0BFF]+|[\u0C00-\u0C7F]+",
        text
    )

    stop = STOP_WORDS | {
        "में", "में", "का", "की", "के", "और", "से", "को",
        "में", "क्या", "कैसे", "करें", "करना",
        "માં", "માં", "અને", "કે", "શું", "કેવી", "કરવું",
        "me", "mein", "ka", "ki", "ke", "aur", "se", "ko",
        "how", "to", "in", "the"
    }

    return {
        word for word in words
        if len(word) > 1 and word not in stop
    }


def overlap_score(question, source_question):

    q = tokens(question)
    s = tokens(source_question)

    if not q:
        return 0.0

    return len(q.intersection(s)) / len(q)


# ============================================================
# ROMAN HINDI OUTPUT
# ============================================================

DEV_TO_ROMAN = {
    "अ":"a", "आ":"aa", "इ":"i", "ई":"ee", "उ":"u", "ऊ":"oo",
    "ए":"e", "ऐ":"ai", "ओ":"o", "औ":"au", "ऋ":"ri",
    "क":"k", "ख":"kh", "ग":"g", "घ":"gh", "ङ":"ng",
    "च":"ch", "छ":"chh", "ज":"j", "झ":"jh", "ञ":"ny",
    "ट":"t", "ठ":"th", "ड":"d", "ढ":"dh", "ण":"n",
    "त":"t", "थ":"th", "द":"d", "ध":"dh", "न":"n",
    "प":"p", "फ":"ph", "ब":"b", "भ":"bh", "म":"m",
    "य":"y", "र":"r", "ल":"l", "व":"v", "श":"sh",
    "ष":"sh", "स":"s", "ह":"h", "क़":"q", "ख़":"kh",
    "ग़":"gh", "ज़":"z", "फ़":"f", "ड़":"r", "ढ़":"rh"
}

VOWEL_SIGNS = {
    "ा":"aa", "ि":"i", "ी":"ee", "ु":"u", "ू":"oo",
    "े":"e", "ै":"ai", "ो":"o", "ौ":"au", "ृ":"ri", "ं":"n",
    "ः":"h", "ँ":"n", "्":""
}

def devanagari_to_roman(text):
    text = str(text)
    out = []
    i = 0

    while i < len(text):
        ch = text[i]

        if ch in DEV_TO_ROMAN:
            base = DEV_TO_ROMAN[ch]
            if i + 1 < len(text) and text[i + 1] in VOWEL_SIGNS:
                out.append(base + VOWEL_SIGNS[text[i + 1]])
                i += 2
                continue
            if i + 1 < len(text) and text[i + 1] == "्":
                out.append(base)
                i += 2
                continue
            out.append(base)
            i += 1
            continue

        if ch in VOWEL_SIGNS:
            out.append(VOWEL_SIGNS[ch])
        elif ch == "।":
            out.append(".")
        else:
            out.append(ch)
        i += 1

    result = "".join(out)
    result = re.sub(r"\s+", " ", result).strip()

    # Normalize common spellings produced by the simple character-based
    # transliterator so Roman Hindi is easier to read.
    roman_fixes = {
        "bhaaee": "bhai",
        "senteemeetr": "centimeter",
        "paanee": "pani",
        "bhre": "bhare",
        "rhne": "rahne",
        "phsl": "fasal",
        "koee": "koi",
        "nheen": "nahin",
        "hotaa": "hota",
        "dhnyvaad": "dhanyavaad",
    }
    words = result.split()
    result = " ".join(roman_fixes.get(word.lower(), word) for word in words)
    return result


# ============================================================
# SAFETY FILTER
# ============================================================

RESTRICTED_TERMS = [
    "pesticide", "insecticide", "fungicide",
    "कीटनाशक", "फफूंदनाशक", "स्प्रे",
    "જંતુનાશક", "કીટનાશક", "ફૂગનાશક", "સ્પ્રે",
    "છંટકાવ", "છાંટવું",
    "chlorpyrifos", "imidacloprid",
    "carbendazim", "mancozeb", "emamectin",
    "planofix", "streptocycline", "fipronil",
    "tricyclazole", "indoxacarb", "cartap",
    "spray", "spraying", "छिड़काव", "छिड़काव"
]



def unsafe_answer(answer, topic=None):

    answer = str(answer).lower()

    if any(term in answer for term in RESTRICTED_TERMS):
        return True

    # Do not give unverified numerical fertilizer doses.
    if topic == "Nutrient Management":

        dose_pattern = (
            r"\b\d+(?:\.\d+)?\s*"
            r"(?:kg|kgs|gram|grams|gm|g|mg|litre|liter|"
            r"hectare|acre|quintal)\b"
            r"|किलोग्राम|ग्राम|प्रति एकड़|प्रति हेक्टेयर"
            r"|કિલોગ્રામ|ગ્રામ|પ્રતિ એકર|પ્રતિ હેક્ટર"
        )

        if re.search(dose_pattern, answer):
            return True

    return False



# ============================================================
# HUMAN SUPPORT
# ============================================================

def show_human_help(language="Hindi"):

    print("\n--------------------------------")
    if language == "Gujarati":
        print("માનવ કૃષિ સહાય")
        print("નજીકના KVK નો સંપર્ક કરો.")
    else:
        print("मानव कृषि सहायता (Human Support)")
        print("नजदीकी KVK से भी संपर्क करें।")
    print("Kisan Call Centre:", KCC_NUMBER)
    print("--------------------------------")


def abstain(message, language="Hindi"):

    if language == "Gujarati":
        roman_hindi_markers = re.search(
            r"\b(?:aur|hai|ho|mila|nahi|nahin|paya|se|ki|ka|ke)\b",
            message.lower(),
        )
        source = detect_language(message)
        if roman_hindi_markers:
            message = (
                "માફ કરશો, આ પ્રશ્ન માટે વિશ્વસનીય KCC માહિતી મળી નથી. "
                "ખોટી સલાહ ટાળવા માટે જવાબ આપવામાં આવતો નથી."
            )
        elif source in {"Hindi", "English"}:
            translated_message = translate_text(
                message,
                source,
                "Gujarati",
            )
            if translated_message and dominant_script(translated_message) == "Gujarati":
                message = translated_message
            else:
                message = (
                    "માફ કરશો, આ પ્રશ્ન માટે વિશ્વસનીય KCC માહિતી મળી નથી. "
                    "ખોટી સલાહ ટાળવા માટે જવાબ આપવામાં આવતો નથી."
                )

    print("\nAgriSathi:", message)
    if language == "Gujarati":
        print("કૃપા કરીને કૃષિ નિષ્ણાતની સલાહ લો.")
    else:
        print("कृपया कृषि विशेषज्ञ से सलाह लें.")
    show_human_help(language)


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve(query, crop, topic):

    if crop:
        indices = [
            i for i in range(len(df))
            if crop_matches(df.iloc[i]["Crop"], crop)
        ]
    elif topic in GLOBAL_TOPICS:
        indices = [
            i for i in range(len(df))
            if str(df.iloc[i]["Crop"]).strip().lower() == "others"
        ]
    else:
        indices = list(range(len(df)))

    if topic:
        matching_indices = [
            i for i in indices
            if topic_matches(df.iloc[i], topic)
        ]

        if not matching_indices and topic in GLOBAL_TOPICS:
            matching_indices = [
                i for i in range(len(df))
                if str(df.iloc[i]["Crop"]).strip().lower() == "others"
                and topic_matches(df.iloc[i], topic)
            ]

        if not matching_indices and not crop:
            matching_indices = [
                i for i in range(len(df))
                if topic_matches(df.iloc[i], topic)
            ]

        indices = matching_indices

    if not indices:
        return []

    query_vector = create_embedding(query)

    scores = np.dot(embeddings[indices], query_vector)

    candidate_k = max(TOP_K, 20)
    order = np.argsort(scores)[::-1][:candidate_k]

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
# ROMAN HINDI SEARCH NORMALIZATION
# ============================================================

ROMAN_HINDI_TO_ENGLISH = {
    "dhan": "paddy",
    "chawal": "rice",
    "makka": "maize",
    "gehun": "wheat",
    "sarson": "mustard",
    "sinchai": "irrigation",
    "sinchaai": "irrigation",
    "sinchayi": "irrigation",
    "pani": "water",
    "khad": "fertilizer",
    "khaad": "fertilizer",
    "urvarak": "fertilizer",
    "beej": "seed",
    "kism": "variety",
    "buvai": "sowing",
    "boai": "sowing",
    "rog": "disease",
    "bimari": "disease",
    "keet": "pest",
    "keeda": "insect",
    "kaise": "how",
    "kare": "do",
    "karna": "do",
    "me": "in",
    "mein": "in",
    "ke": "of",
    "ki": "of",
    "ka": "of"
}


def roman_hindi_to_english(text):
    words = re.findall(r"[a-z]+|[^a-z]+", str(text).lower())
    out = []

    for part in words:
        if re.fullmatch(r"[a-z]+", part):
            out.append(ROMAN_HINDI_TO_ENGLISH.get(part, part))
        else:
            out.append(part)

    return "".join(out)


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
            "Filhaal is language ke liye verified answer support available nahi hai.",
            language,
        )
        return

    if language == "Hindi":
        search_query = translate_text(query, "Hindi", "English")

        if not search_query:
            abstain("Question translation nahi ho paya.", language)
            return

        print("English Search Query:", search_query)

    elif language == "Gujarati":
        # Gujarati queries have been unreliable through the local
        # Gujarati-to-English model, so retrieve from the original script.
        search_query = query
        print("Gujarati Search Query (used directly):", search_query)

    elif language == "Roman Hindi":
        search_query = roman_hindi_to_english(query)
        print("English Search Query:", search_query)

    else:
        search_query = query

    # Detect topic from both normalized search text and original query.
    topic = detect_topic(search_query)

    if not topic:
        topic = detect_topic(query)

    print("Detected Topic:", topic or "General")

    crop = detect_crop(query)

    if not crop and not topic:
        abstain("फसल या प्रश्न का विषय स्पष्ट नहीं हुआ।", language)
        return

    if not crop and topic not in CROP_AGNOSTIC_TOPICS:
        abstain("कृपया फसल का नाम भी बताएं।", language)
        return

    print("Detected Crop:", crop or "Not required for this topic")

    specific_disease_terms = [
        "blight", "blast", "rot", "smut", "rust", "wilt",
        "leaf spot", "brown spot", "gummosis", "dieback", "tikka",
        "badbu", "dhbba", "धब्बा",
        "ડાઘ", "સડો", "રસ્ટ", "બ્લાસ્ટ", "વિલ્ટ", "ફૂગ"
    ]

    if (
        topic == "Disease Management"
        and not any(
            term in search_query.lower()
            for term in specific_disease_terms
        )
    ):
        abstain(
            "कृपया रोग का नाम या फसल में दिखाई देने वाले लक्षण बताएं।",
            language,
        )
        return

    results = retrieve(search_query, crop, topic)

    if not results:
        abstain("Matching crop aur topic source record nahi mila.", language)
        return

    print("\nTop retrieved records:")

    for result in results[:TOP_K]:
        print(
            "Similarity:", round(result["score"], 3),
            "| Overlap:", round(result["overlap"], 3),
            "| Category:", result["row"]["QueryType"],
            "| Source:", source_language(result["row"])
        )

    valid_candidates = []

    for result in results:

        row = result["row"]
        answer = str(row["KccAns"]).strip()
        similarity_threshold = 0.50 if language == "Gujarati" else MIN_SIMILARITY

        if result["score"] < similarity_threshold:
            continue

        # Gujarati queries have no same-script records in the verified
        # dataset, so lexical overlap is unavailable for those searches.
        if (
            language != "Gujarati"
            and result["overlap"] < MIN_OVERLAP
            and result["score"] < 0.72
        ):
            continue

        if source_language(row) == "Unknown":
            continue

        if unsafe_answer(answer, topic):
            continue

        valid_candidates.append(result)

    selected = None

    if valid_candidates:
        if language == "Gujarati":
            # Prefer a verified Gujarati-script KCC answer rather than
            # translating a Hindi/English answer whenever one is available.
            gujarati_candidates = [
                item for item in valid_candidates
                if source_language(item["row"]) == "Gujarati"
            ]
            selected = (
                gujarati_candidates[0]
                if gujarati_candidates
                else valid_candidates[0]
            )
        else:
            selected = valid_candidates[0]

    if selected is None:
        abstain(
            "Reliable aur verified matching source nahi mila.",
            language,
        )
        return

    row = selected["row"]
    answer = str(row["KccAns"]).strip()
    lang = source_language(row)

    # Convert the verified source answer into the user's requested form.
    if language == "Hindi":
        if lang == "English":
            final_answer = translate_text(answer, "English", "Hindi")
        else:
            final_answer = answer

    elif language == "English":
        if lang == "Hindi":
            final_answer = translate_text(answer, "Hindi", "English")
        elif lang == "Gujarati":
            final_answer = translate_text(answer, "Gujarati", "English")
        else:
            final_answer = answer

    elif language == "Gujarati":
        if lang == "Gujarati":
            final_answer = answer
        elif lang == "English":
            final_answer = translate_text(answer, "English", "Gujarati")
        elif lang == "Hindi":
            # Hindi -> English -> Gujarati, using the two verified
            # translation directions already available offline.
            english_answer = translate_text(answer, "Hindi", "English")
            final_answer = (
                translate_text(english_answer, "English", "Gujarati")
                if english_answer
                else None
            )
        else:
            final_answer = None

    elif language == "Roman Hindi":
        if lang == "Hindi":
            final_answer = devanagari_to_roman(answer)
        elif lang == "English":
            hindi_answer = translate_text(answer, "English", "Hindi")
            final_answer = (
                devanagari_to_roman(hindi_answer)
                if hindi_answer
                else None
            )
        elif lang == "Gujarati":
            english_answer = translate_text(answer, "Gujarati", "English")
            hindi_answer = (
                translate_text(english_answer, "English", "Hindi")
                if english_answer
                else None
            )
            final_answer = (
                devanagari_to_roman(hindi_answer)
                if hindi_answer
                else None
            )
        else:
            final_answer = None

    else:
        final_answer = answer

    if not final_answer:
        abstain("Answer translation available nahi hai.", language)
        return

    expected_script = {
        "Hindi": "Devanagari",
        "Gujarati": "Gujarati",
        "Roman Hindi": "Latin",
        "English": "Latin"
    }.get(language, "Latin")

    if dominant_script(final_answer) != expected_script:
        abstain("Final answer ki language verify nahi hui.", language)
        return

    if len(final_answer.split()) > 80:
        abstain("Answer 80-word limit se zyada hai.", language)
        return

    print("\nMatched Crop:", row["Crop"])
    print("Matched Category:", row["QueryType"])
    print("Source Language:", lang)
    print("Similarity:", round(selected["score"], 3))

    print("\nAgriSathi Answer:")
    print(final_answer)

    print("\nAnswer Language:", language)
    print("Source: KCC knowledge base")

    show_human_help(language)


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
