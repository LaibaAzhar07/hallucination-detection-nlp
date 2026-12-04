# Hallucination Detection in LLM Outputs

**COMSATS University Islamabad — Department of Computer Science**  
BS Artificial Intelligence | Natural Language Processing (NLP)  
**Student:** Laiba Azhar (FA23-BAI-024) | **Instructor:** Sir Tanveer | **Lab Supervisor:** Sir Zaeem

---

## Project Overview

This project builds an NLP classifier that detects hallucinations in Large Language Model (LLM) outputs. Given a (context, response) pair, the classifier predicts whether the response is **faithful** or **hallucinated**.

The system fine-tunes a **BERT-base** transformer model on the **HaluEval** benchmark dataset and compares it against two baselines:
- **ROUGE-L** lexical overlap baseline
- **NLI (Natural Language Inference)** entailment baseline

---

## Repository Structure

```
hallucination-detection-nlp/
├── data/
│   ├── raw/              # Raw downloaded HaluEval data
│   └── processed/        # Tokenized, balanced, split datasets
├── notebooks/
│   ├── 01_EDA.ipynb              # Exploratory Data Analysis
│   ├── 02_baselines.ipynb        # ROUGE-L and NLI baselines
│   └── 03_bert_training.ipynb    # BERT fine-tuning and evaluation
├── src/
│   ├── data_loader.py    # HaluEval download and preprocessing
│   ├── baselines.py      # ROUGE-L and NLI baseline implementations
│   ├── model.py          # BERT classifier architecture
│   ├── train.py          # Training loop
│   ├── evaluate.py       # Evaluation metrics
│   └── visualize.py      # Result plots and heatmaps
├── models/               # Saved model checkpoints
├── results/
│   ├── plots/            # Confusion matrices, ROC curves, metric bars
│   └── metrics/          # JSON files with evaluation results
├── requirements.txt
└── README.md
```

---

## Methodology

### Dataset
- **HaluEval** benchmark: publicly available hallucination evaluation dataset for LLM outputs across QA, dialogue, and summarization tasks
- Supplemented with the **TRUE dataset** for factual consistency evaluation

### Preprocessing
- HuggingFace tokenizer (BERT/RoBERTa tokenizer)
- Sentence-pair encoding: `[CLS] context [SEP] response [SEP]`
- Class balancing via oversampling when hallucination-to-faithful ratio is skewed

### Model
- Fine-tuned **BERT-base-uncased** with binary classification head
- Input: concatenated `(context [SEP] response)` token sequence
- Output: probability score for `hallucinated` class

### Baselines
1. **ROUGE-L**: Lexical overlap score between context and response — low overlap → likely hallucination
2. **NLI**: Pre-trained `cross-encoder/nli-deberta-v3-small` entailment model — `contradiction` class → hallucination

### Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score (macro and per-class)
- AUC-ROC
- Matthews Correlation Coefficient (MCC)

---

## Results Summary

| Model | Accuracy | F1 (macro) | AUC-ROC | MCC |
|-------|----------|------------|---------|-----|
| ROUGE-L Baseline | — | — | — | — |
| NLI Baseline | — | — | — | — |
| BERT Fine-tuned | — | — | — | — |

*(Populated after training — see `results/metrics/`)*

---

## Setup & Usage

```bash
# 1. Clone the repository
git clone https://github.com/Laiba-Azhar0707/hallucination-detection-nlp.git
cd hallucination-detection-nlp

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download and preprocess dataset
python src/data_loader.py

# 4. Run baselines
python src/baselines.py

# 5. Train BERT classifier
python src/train.py

# 6. Evaluate all models
python src/evaluate.py

# 7. Generate visualizations
python src/visualize.py
```

---

## Expected Outcomes

- Trained hallucination detection classifier achieving ≥82% F1-Score on HaluEval test split
- Interpretability outputs (attention heatmaps, SHAP plots)
- Comparative analysis across three detection approaches
- Clean, documented codebase suitable for portfolio demonstration

---

## References

- Ahadian, P., & Guan, Q. (2025). A Survey on Hallucination in Large Language and Foundation Models. *Preprints.org*
- arXiv:2510.06265v3 — Large Language Models Hallucination: A Comprehensive Survey
- arXiv:2404.12041v4 — A Survey of Automatic Hallucination Evaluation on Natural Language Generation
- Cui et al. (2024). OPDAI at SemEval-2024 Task 6. *SemEval 2024*
- Ji, Z., et al. (2023). Survey of Hallucination in Natural Language Generation. *ACM Computing Surveys, 55*(12), 1–38
