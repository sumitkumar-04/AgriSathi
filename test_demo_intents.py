import unittest
from unittest.mock import patch

import demo


class TestDemoIntentDetection(unittest.TestCase):

    def test_specific_crop_aliases_are_not_confused(self):
        self.assertEqual(
            demo.detect_crop("Nutrient management in sweet potato"),
            "Sweet Potato",
        )
        self.assertTrue(demo.crop_matches("Sweet Potato", "Sweet Potato"))
        self.assertFalse(demo.crop_matches("Potato", "Sweet Potato"))

        self.assertEqual(
            demo.detect_crop("Pigeon pea varieties"),
            "Pigeon pea",
        )
        self.assertEqual(demo.detect_crop("Pea varieties"), "Pea (Vegetable)")

    def test_common_dataset_crop_spellings_are_recognized(self):
        self.assertEqual(demo.detect_crop("Soyabean market price"), "Soybean")
        self.assertEqual(demo.detect_crop("Toria crop variety"), "Mustard")
        self.assertEqual(demo.detect_crop("Coriander crop pest"), "Coriander")
        self.assertEqual(demo.detect_crop("Sowing time of cumin"), "Cumin")

    def test_crop_independent_intents_are_detected(self):
        questions = {
            "PM Kisan Samman Nidhi scheme": "Government Schemes",
            "Kisan Credit Card loan information": "Credit",
            "onion market price in mandi": "Market Information",
            "soil testing laboratory": "Soil Testing",
            "weather forecast": "Weather",
            "poultry animal husbandry": "Animal Management",
            "ammonia problem in pond": "Tank Management",
            "Azolla cultivation": "Azolla Management",
        }

        for question, expected_topic in questions.items():
            with self.subTest(question=question):
                self.assertEqual(demo.detect_topic(question), expected_topic)
                self.assertIn(expected_topic, demo.CROP_AGNOSTIC_TOPICS)

    def test_micro_irrigation_is_not_confused_with_general_irrigation(self):
        self.assertEqual(
            demo.detect_topic("water management in potato crop"),
            "Water Management",
        )
        self.assertEqual(
            demo.detect_topic("when should I irrigate potato?"),
            "Irrigation",
        )

    def test_detected_topics_match_their_kcc_categories(self):
        cases = [
            ("KCC scheme", "Government Schemes", "Government Schemes"),
            ("market price", "Market Information", "Market Information"),
            ("soil test", "Soil Testing", "Soil Testing"),
            ("weed management", "Weed Management", "Weed Management"),
            ("water management", "Water Management", "Water Management"),
            ("seed variety", "Seed Management", "Seeds and Planting Material"),
            ("azolla cultivation", "Azolla Management", "Government Schemes"),
        ]

        for question, topic, category in cases:
            with self.subTest(topic=topic, category=category):
                self.assertTrue(
                    demo.topic_matches(
                        {"QueryType": category, "QueryText": question},
                        topic,
                    )
                )

    def test_global_topic_retrieval_uses_crop_independent_records(self):
        rows = demo.pd.DataFrame([
            {
                "Crop": "Others",
                "QueryType": "Government Schemes",
                "QueryText": "PM Kisan scheme",
                "KccAns": "Contact the agriculture office for scheme details.",
                "answer_language": "English/Roman",
            },
            {
                "Crop": "Tomato",
                "QueryType": "Plant Protection",
                "QueryText": "Tomato disease management",
                "KccAns": "A verified tomato answer.",
                "answer_language": "English/Roman",
            },
        ])
        vectors = demo.np.zeros((2, 384), dtype=demo.np.float32)
        vectors[:, 0] = 1

        with (
            patch.object(demo, "df", rows),
            patch.object(demo, "embeddings", vectors),
            patch.object(
                demo,
                "create_embedding",
                return_value=vectors[0],
            ),
        ):
            results = demo.retrieve(
                "PM Kisan scheme",
                crop=None,
                topic="Government Schemes",
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["row"]["Crop"], "Others")


if __name__ == "__main__":
    unittest.main()
