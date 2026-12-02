
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_PATH = "models/indictrans2-en-indic"

print("Loading IndicTrans2 model...")

try:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True
    )

    model.eval()
    print("Model loaded successfully!")

    text = "eng_Latn hin_Deva The farmer should contact the nearest KVK."

    inputs = tokenizer(
        [text],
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

    translated = tokenizer.batch_decode(
        output,
        skip_special_tokens=True
    )

    print("\nOriginal: The farmer should contact the nearest KVK.")
    print("Translated:", translated[0])
    print("\nTRANSLATION TEST COMPLETED")

except Exception as e:
    print("\nMODEL TEST FAILED")
    print(type(e).__name__, str(e))
