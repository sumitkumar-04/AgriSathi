
import torch
from transformers import AutoModel, PreTrainedTokenizerFast

MODEL_PATH = "multilingual_search_model"

print("Loading tokenizer...")

tokenizer = PreTrainedTokenizerFast(
    tokenizer_file=f"{MODEL_PATH}/tokenizer.json",
    unk_token="<unk>",
    pad_token="<pad>",
    cls_token="<s>",
    sep_token="</s>",
    mask_token="<mask>"
)

print("Loading BERT model...")

model = AutoModel.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

text = ["मक्का में कौन सी खाद डालनी चाहिए?"]

inputs = tokenizer(
    text,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

with torch.no_grad():
    output = model(**inputs)
    hidden = output.last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1)
    pooled = (hidden * mask).sum(1) / mask.sum(1)

print("SUCCESS")
print("Embedding shape:", pooled.shape)
print("Dimension:", pooled.shape[-1])
