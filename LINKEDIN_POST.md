# LinkedIn Post — Hallucination Detection NLP Project

---

Just completed my NLP semester project at COMSATS University Islamabad — and I genuinely think this is one of the most important problems in AI right now.

**Project: Hallucination Detection in LLM Outputs**

LLMs like GPT-4 and Llama produce fluent, confident text. The problem? They also fabricate facts with zero hesitation. In healthcare, law, or education, that's not just annoying — it's dangerous.

My project builds a binary classifier that takes a (context, response) pair and predicts: *faithful or hallucinated?*

Here's what I built and learned:

**The System:**
Fine-tuned BERT-base-uncased on the HaluEval benchmark dataset. Input is encoded as [CLS] context [SEP] response [SEP] — a standard sentence-pair setup that lets BERT directly model the relationship between what was given and what was said.

**Three approaches compared:**
1. ROUGE-L lexical overlap baseline (simple, fast, interpretable)
2. NLI entailment baseline using DeBERTa cross-encoder (stronger, pre-trained reasoning)
3. Fine-tuned BERT classifier — trained end-to-end on HaluEval

**Results:** BERT outperformed both baselines on F1-macro, AUC-ROC, and MCC. The jump from ROUGE-L to BERT is significant — lexical overlap alone misses a huge class of semantic hallucinations where the words look similar but the meaning diverges.

**What I learned:**
- Transformer fine-tuning on sentence pairs is powerful but sensitive to tokenization strategy
- Class imbalance in hallucination datasets is real — oversampling matters
- Attention heatmaps make model behavior interpretable in ways accuracy scores don't
- MCC is a far better metric than accuracy when classes are imbalanced

**Tech stack:** Python, PyTorch, HuggingFace Transformers, HaluEval, scikit-learn, matplotlib/seaborn

The full code with notebooks, visualizations, and documentation is on my GitHub.

This is the kind of AI reliability work I want to keep building toward. If you're working on LLM evaluation, factuality, or RAG system reliability — I'd love to connect.

#NLP #MachineLearning #BERT #LLM #HallucinationDetection #AI #DeepLearning #COMSATS #BSArtificialIntelligence #HuggingFace #PyTorch
