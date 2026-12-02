from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "models/indictrans2-en-indic",
    trust_remote_code=True,
    local_files_only=True
)

print("Tokenizer class:", type(tokenizer).__name__)

print("\nTokenizer attributes containing 'lang':")
for name in dir(tokenizer):
    if "lang" in name.lower():
        try:
            print(name, "=", getattr(tokenizer, name))
        except Exception:
            print(name)

print("\nTesting language tags:")

for code in ["hin_Deva", "guj_Gujr", "tam_Taml", "tel_Telu"]:
    text = f"eng_Latn {code} Hello farmer"
    try:
        result = tokenizer([text], return_tensors="pt")
        print(code, "ACCEPTED")
    except Exception as e:
        print(code, "FAILED:", str(e))