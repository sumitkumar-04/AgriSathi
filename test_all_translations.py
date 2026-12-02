
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

EN_INDIC = "models/indictrans2-en-indic"
INDIC_EN = "models/indictrans2-indic-en"

LANGUAGES = {
    "Hindi": "hin_Deva",
    "Gujarati": "guj_Gujr",
    "Tamil": "tam_Taml",
    "Telugu": "tel_Telu"
}

def load_model(path):
    tokenizer = AutoTokenizer.from_pretrained(
        path, trust_remote_code=True, local_files_only=True
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        path, trust_remote_code=True, local_files_only=True
    )
    model.eval()
    return tokenizer, model

def translate(tokenizer, model, text, source, target):
    tagged_text = f"{source} {target} {text}"

    inputs = tokenizer(
        [tagged_text],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            num_beams=3,
            max_length=128
        )

    return tokenizer.batch_decode(
        output, skip_special_tokens=True
    )[0]

try:
    print("Loading English-to-Indic model...")
    en_tokenizer, en_model = load_model(EN_INDIC)

    print("Loading Indic-to-English model...")
    indic_tokenizer, indic_model = load_model(INDIC_EN)

    print("\nENGLISH TO INDIAN LANGUAGES")
    sentence = "The farmer should contact the nearest KVK."

    for language, code in LANGUAGES.items():
        try:
            result = translate(
                en_tokenizer, en_model,
                sentence, "eng_Latn", code
            )
            print(f"{language}: {result}")
        except Exception as e:
            print(f"{language} FAILED: {type(e).__name__}: {e}")

    print("\nHINDI TO ENGLISH")
    hindi = "किसान को निकटतम कृषि विज्ञान केंद्र से संपर्क करना चाहिए।"

    result = translate(
        indic_tokenizer, indic_model,
        hindi, "hin_Deva", "eng_Latn"
    )

    print("English:", result)
    print("\nALL TRANSLATION TESTS FINISHED")

except Exception as e:
    print("\nTEST FAILED:", type(e).__name__, str(e))
