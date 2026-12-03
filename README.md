# Agriculture SLM - Offline Farmer Assistant

## Project Overview
An agriculture-focused assistant prototype using a fine-tuned
Qwen2.5-0.5B-Instruct model and multilingual semantic retrieval
over Kisan Call Centre (KCC) question-answer records.

## Main Features
- Agriculture question extraction into JSON.
- Crop identification.
- Multilingual semantic search over KCC records.
- Retrieval of relevant agriculture answers.
- Gujarati answer translation for supported retrieval results.
- Category-aware retrieval for crop advice and crop-independent topics such as
  schemes, credit, markets, soil testing, weather and contact information.
- Basic safety filtering and abstention.
- PM Kisan topic-specific search.
- Official website routing for scheme information.

## Dataset
- KCC source dataset.
- 16,706 unique question-answer records used in retrieval.
- Task 1 training: 226,226 records.
- Task 1 validation: 25,137 records.
- Evaluation: 100 provided test questions.

## Model
- Base model: Qwen2.5-0.5B-Instruct
- Fine-tuning: LoRA
- Epochs: 1
- LoRA rank: 8
- LoRA alpha: 16
- Learning rate: 2e-4

## Evaluation
- Test samples: 100
- Valid JSON: 100%
- Crop accuracy: 84%
- Native Hindi crop accuracy: 68%
- Roman Hindi crop accuracy: 100%

These are results on the provided test set only.
Category and entity accuracy are not reported because
training and test label definitions are mismatched.

## Safety and Limitations
- Retrieval results may be irrelevant despite high similarity.
- Basic keyword and similarity filters are not a guarantee
  of factual correctness.
- Old scheme information may be outdated.
- Pesticide dosage and disease advice require authoritative
  source verification.
- Gujarati answers use machine translation from verified KCC
  records; translation accuracy is not guaranteed. Other
  language combinations may still return the source language.
- Unsupported questions should be escalated to a KVK or
  Kisan Call Centre.
- Crop-specific questions without a clear crop name may prompt the farmer for
  clarification. Answers with unverified chemical or fertilizer-dose advice
  are withheld rather than guessed.

## Running
Run the Kaggle notebook cells in sequence.
The model adapter, search model, embeddings, dataset and
evaluation results are stored in AGRI_SLM_FINAL.
Task 1 classifiers are cached in `.cache/task1_classifiers.joblib` after the
first run; the cache is rebuilt automatically when the training data or
scikit-learn version changes.

## AI Tool Disclosure
AI assistance was used during development for coding guidance,
debugging and documentation. The developer should be able to
explain the implementation and limitations.
# AgriSathi
# AgriSathi
