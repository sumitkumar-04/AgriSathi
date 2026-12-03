# Model Card: Agriculture SLM

## Model Name
Agriculture SLM - Farmer Assistant Prototype

## Base Model
Qwen/Qwen2.5-0.5B-Instruct

## Intended Use
Agriculture query extraction and retrieval of potentially
relevant historical Kisan Call Centre responses.

## Architecture
1. Qwen2.5-0.5B-Instruct fine-tuned using LoRA for Task 1.
2. Multilingual Sentence Transformer:
   paraphrase-multilingual-MiniLM-L12-v2
3. Semantic retrieval over 16,706 KCC question-answer records.
4. Basic topic filters and safety abstention checks.

## Training Configuration
- Epochs: 1
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- Learning rate: 0.0002
- Training steps: 14,140

## Evaluation Results
Test set size: 100

- Valid JSON predictions: 100%
- Overall crop accuracy: 84%
- Native Hindi crop accuracy: 68%
- Roman Hindi crop accuracy: 100%

Category and entity metrics are omitted due to a mismatch
between training labels and test label definitions.

## Limitations
- Test set is small and does not establish general performance.
- Roman Hindi and other language coverage needs further testing.
- Retrieval similarity does not guarantee answer correctness.
- Historical KCC responses may be outdated or inconsistent.
- Gujarati answers use local IndicTrans2 translation from
  verified KCC records; translation accuracy is not guaranteed.
- Same-language answers are not guaranteed for every language
  combination.
- Safety filters are basic and require further validation.

## Safety
Do not treat retrieved pesticide doses, disease treatments,
or old government scheme information as verified current advice.
When reliable supporting information is unavailable, abstain
and direct the farmer to a relevant KVK or Kisan Call Centre.

## AI Assistance Disclosure
AI tools assisted with coding, debugging and documentation.
