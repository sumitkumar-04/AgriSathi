
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

path = "models/indictrans2-indic-en"

tokenizer = AutoTokenizer.from_pretrained(
    path,
    trust_remote_code=True,
    local_files_only=True
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    path,
    trust_remote_code=True,
    local_files_only=True
)

model.eval()

questions = [
    "मक्का में बुवाई के समय कौन सी खाद डालनी चाहिए?",
    "धान में कौन सा रोग लगता है?"
]

for question in questions:

    tagged = "hin_Deva eng_Latn " + question

    inputs = tokenizer(
        [tagged],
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
    )[0]

    print("\nHindi:", question)
    print("English:", translated)
