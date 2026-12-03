import os
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from indic_transliteration import sanscript


LANGUAGE_CODES = {
    "English": "eng_Latn",
    "Hindi": "hin_Deva",
    "Gujarati": "guj_Gujr",
    "Tamil": "tam_Taml",
    "Telugu": "tel_Telu",
}

SCRIPT_LANGUAGES = {
    "Devanagari": "Hindi",
    "Gujarati": "Gujarati",
    "Tamil": "Tamil",
    "Telugu": "Telugu",
    "Latin": "English",
}


@lru_cache(maxsize=1)
def _load_models(base_dir):
    en_indic_path = os.path.join(base_dir, "models", "indictrans2-en-indic")
    indic_en_path = os.path.join(base_dir, "models", "indictrans2-indic-en")

    en_tokenizer = AutoTokenizer.from_pretrained(
        en_indic_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    en_model = AutoModelForSeq2SeqLM.from_pretrained(
        en_indic_path,
        trust_remote_code=True,
        local_files_only=True,
    ).to("cpu")

    indic_tokenizer = AutoTokenizer.from_pretrained(
        indic_en_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    indic_model = AutoModelForSeq2SeqLM.from_pretrained(
        indic_en_path,
        trust_remote_code=True,
        local_files_only=True,
    ).to("cpu")

    en_model.eval()
    indic_model.eval()
    return en_tokenizer, en_model, indic_tokenizer, indic_model


def _translate_one_way(text, source, target, base_dir):
    en_tokenizer, en_model, indic_tokenizer, indic_model = _load_models(
        os.path.abspath(base_dir)
    )

    if source == "English":
        tokenizer, model = en_tokenizer, en_model
    else:
        tokenizer, model = indic_tokenizer, indic_model

    tagged_text = f"{LANGUAGE_CODES[source]} {LANGUAGE_CODES[target]} {text}"
    inputs = tokenizer(
        [tagged_text],
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    inputs = {key: value.to("cpu") for key, value in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            num_beams=3,
            max_length=256,
        )

    result = tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
    if target == "Gujarati":
        result = sanscript.transliterate(
            result,
            sanscript.DEVANAGARI,
            sanscript.GUJARATI,
        )
    return result


def translate_text(text, source, target, base_dir):
    text = str(text).strip()
    if not text:
        return None

    if source not in LANGUAGE_CODES or target not in LANGUAGE_CODES:
        raise ValueError(f"Unsupported translation pair: {source} -> {target}")

    if source == target:
        return text

    if source != "English" and target != "English":
        english_text = _translate_one_way(text, source, "English", base_dir)
        if not english_text:
            return None
        return _translate_one_way(english_text, "English", target, base_dir)

    return _translate_one_way(text, source, target, base_dir)


def detect_script_language(text):
    counts = {
        "Devanagari": 0,
        "Latin": 0,
        "Gujarati": 0,
        "Tamil": 0,
        "Telugu": 0,
    }

    for char in str(text):
        codepoint = ord(char)
        if 0x0900 <= codepoint <= 0x097F:
            counts["Devanagari"] += 1
        elif 0x0041 <= codepoint <= 0x024F:
            counts["Latin"] += 1
        elif 0x0A80 <= codepoint <= 0x0AFF:
            counts["Gujarati"] += 1
        elif 0x0B80 <= codepoint <= 0x0BFF:
            counts["Tamil"] += 1
        elif 0x0C00 <= codepoint <= 0x0C7F:
            counts["Telugu"] += 1

    total = sum(counts.values())
    if not total:
        return None

    script, count = max(counts.items(), key=lambda item: item[1])
    if count / total < 0.60:
        return None

    return SCRIPT_LANGUAGES[script]


def translate_to_language(text, target, base_dir):
    source = detect_script_language(text)
    if source is None:
        return None
    return translate_text(text, source, target, base_dir)
