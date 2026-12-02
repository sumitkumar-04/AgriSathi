
import re

CROP_ALIASES = {
    "Paddy (Dhan)": [
        "paddy", "rice", "dhan", "धान", "चावल", "nel", "நெல்"
    ],
    "Wheat": [
        "wheat", "gehun", "गेहूं", "கோதுமை"
    ],
    "Maize (Makka)": [
        "maize", "corn", "makka", "मक्का", "మొక్కజొన్న"
    ],
    "Groundnut (pea nut/mung phalli)": [
        "groundnut", "peanut", "mung phalli",
        "moongphali", "मूंगफली", "వేరుశనగ"
    ],
    "Black Gram (urd bean)": [
        "black gram", "urd", "urad", "urd bean",
        "urad dal", "उड़द", "उड़द दाल"
    ],
    "Cotton (Kapas)": [
        "cotton", "kapas", "कपास"
    ],
    "Mustard": [
        "mustard", "sarson", "सरसों"
    ],
    "Soybean (bhat)": [
        "soybean", "soya", "सोयाबीन"
    ],
    "Tomato": [
        "tomato", "tamatar", "टमाटर"
    ],
    "Brinjal": [
        "brinjal", "eggplant", "baingan", "बैंगन"
    ],
    "Jatropha": [
        "jatropha", "ratanjot", "रतनजोत"
    ],
    "Cucumber": [
        "cucumber", "खीरा", "kheera"
    ],
    "Bitter Gourd": [
        "bitter gourd", "karela", "करेला"
    ],
    "Chillies": [
        "chilli", "chillies", "chili", "mirch", "मिर्च"
    ],
    "Mango": [
        "mango", "aam", "आम"
    ],
    "Potato": [
        "potato", "aloo", "आलू"
    ],
    "Onion": [
        "onion", "pyaz", "प्याज"
    ],
    "Sugarcane (Noble Cane)": [
        "sugarcane", "ganna", "गन्ना"
    ]
}


def detect_crop(query):
    query = str(query).lower()

    matches = []

    for crop, aliases in CROP_ALIASES.items():
        for alias in aliases:
            pattern = r"(?<!\w)" + re.escape(alias.lower()) + r"(?!\w)"

            if re.search(pattern, query):
                matches.append((crop, len(alias)))

    if not matches:
        return None

    # Prefer the longest matching alias.
    matches.sort(key=lambda x: x[1], reverse=True)

    return matches[0][0]


test_questions = [
    "Farmer asked about caterpillar attack control in Jatropha crop?",
    "Information about flower drop in urd bean crops?",
    "Provide information related to disease management in paddy crop",
    "FARMER ASKED QUERY ON TIKKA LEAF SPOT IN GROUNDNUT",
    "ASKING ABOUT APPLY 19:19:19 OF CUCUMBER",
    "मक्का में यूरिया कब डालना चाहिए?",
    "टमाटर में रोग नियंत्रण कैसे करें?",
    "करेला में फूल झड़ने की समस्या"
]

print("AGRISATHI CROP DETECTION TEST")
print("=" * 55)

for question in test_questions:
    print("\nQuestion:", question)
    print("Detected crop:", detect_crop(question))
