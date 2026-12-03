import unittest
from unittest.mock import patch

from indic_translation import detect_script_language, translate_text


class FakeTensor:
    def to(self, device):
        return self


class FakeTokenizer:
    def __init__(self, decoded_text):
        self.decoded_text = decoded_text
        self.inputs = []

    def __call__(self, texts, **kwargs):
        self.inputs.append(texts[0])
        return {"input_ids": FakeTensor()}

    def batch_decode(self, output, **kwargs):
        return [self.decoded_text]


class FakeModel:
    def generate(self, **kwargs):
        return ["tokens"]


class IndicTranslationTests(unittest.TestCase):
    def test_english_to_gujarati_returns_gujarati_script(self):
        tokenizer = FakeTokenizer("વાવણી કરતા પહેલા ખાતરનો ઉપયોગ કરો.")
        model = FakeModel()

        with patch(
            "indic_translation._load_models",
            return_value=(tokenizer, model, tokenizer, model),
        ):
            result = translate_text(
                "Apply fertilizer before sowing.",
                "English",
                "Gujarati",
                ".",
            )

        self.assertEqual(
            tokenizer.inputs,
            ["eng_Latn guj_Gujr Apply fertilizer before sowing."],
        )
        self.assertEqual(detect_script_language(result), "Gujarati")

    def test_hindi_to_gujarati_uses_english_pivot(self):
        en_tokenizer = FakeTokenizer("વાવણી કરતા પહેલા ખાતરનો ઉપયોગ કરો.")
        indic_tokenizer = FakeTokenizer(
            "Apply fertilizer before sowing."
        )
        en_model = FakeModel()
        indic_model = FakeModel()

        with patch(
            "indic_translation._load_models",
            return_value=(
                en_tokenizer,
                en_model,
                indic_tokenizer,
                indic_model,
            ),
        ):
            result = translate_text(
                "बीज बोने से पहले खाद डालें।",
                "Hindi",
                "Gujarati",
                ".",
            )

        self.assertEqual(
            indic_tokenizer.inputs,
            ["hin_Deva eng_Latn बीज बोने से पहले खाद डालें।"],
        )
        self.assertEqual(
            en_tokenizer.inputs,
            ["eng_Latn guj_Gujr Apply fertilizer before sowing."],
        )
        self.assertEqual(detect_script_language(result), "Gujarati")


if __name__ == "__main__":
    unittest.main()
