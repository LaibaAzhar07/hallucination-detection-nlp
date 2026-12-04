"""
model.py
========
BERT-based binary classifier for hallucination detection.

Architecture:
  - Backbone: bert-base-uncased (or roberta-base, configurable)
  - Input:    [CLS] context [SEP] response [SEP]  (sentence-pair encoding)
  - Head:     Dropout(0.3) → Linear(hidden_size, 2)
  - Output:   Softmax probabilities over {faithful=0, hallucinated=1}
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoConfig

# ── Default config ────────────────────────────────────────────────────────────
DEFAULT_MODEL  = "bert-base-uncased"
MAX_LENGTH     = 512
DROPOUT_RATE   = 0.3
NUM_LABELS     = 2


class HallucinationDetector(nn.Module):
    """
    Fine-tunable BERT/RoBERTa classifier for hallucination detection.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier (bert-base-uncased | roberta-base).
    num_labels : int
        Number of output classes (default 2: faithful, hallucinated).
    dropout : float
        Dropout probability on the [CLS] representation.
    freeze_base : bool
        If True, freeze the transformer backbone (feature-extraction mode).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        num_labels: int = NUM_LABELS,
        dropout: float  = DROPOUT_RATE,
        freeze_base: bool = False,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels

        config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name, config=config)

        if freeze_base:
            for param in self.backbone.parameters():
                param.requires_grad = False

        hidden_size  = config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

        # Weight init for classification head
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor = None,
        labels: torch.Tensor = None,
    ) -> dict:
        """
        Forward pass.

        Returns a dict with keys:
          'logits'      — raw class logits (batch, num_labels)
          'loss'        — cross-entropy loss if labels are provided
          'probabilities' — softmax probs (batch, num_labels)
        """
        kwargs = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.backbone(**kwargs, output_attentions=True)

        # [CLS] representation from the last hidden state
        cls_output = outputs.last_hidden_state[:, 0, :]      # (batch, hidden)
        cls_output = self.dropout(cls_output)
        logits     = self.classifier(cls_output)              # (batch, 2)
        probs      = torch.softmax(logits, dim=-1)

        result = {"logits": logits, "probabilities": probs,
                  "attentions": outputs.attentions}

        if labels is not None:
            loss_fn   = nn.CrossEntropyLoss()
            result["loss"] = loss_fn(logits, labels)

        return result

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


# ── Tokenizer factory ─────────────────────────────────────────────────────────
def get_tokenizer(model_name: str = DEFAULT_MODEL) -> AutoTokenizer:
    """Return a tokenizer for the given model."""
    return AutoTokenizer.from_pretrained(model_name)


# ── Tokenize a batch of (context, response) pairs ────────────────────────────
def tokenize_batch(
    contexts: list,
    responses: list,
    tokenizer: AutoTokenizer,
    max_length: int = MAX_LENGTH,
) -> dict:
    """
    Tokenize sentence pairs using HuggingFace tokenizer.

    Returns a dict of tensors suitable for model.forward().
    """
    return tokenizer(
        contexts,
        responses,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )


# ── Parameter count helper ────────────────────────────────────────────────────
def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


# ── Quick sanity-check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[INFO] Running model sanity check ...")

    tokenizer = get_tokenizer()
    model     = HallucinationDetector()
    model.eval()

    contexts  = ["The capital of France is Paris.", "Water boils at 100°C."]
    responses = ["Paris is the capital of France.", "Water boils at 50°C."]
    labels    = torch.tensor([0, 1])         # faithful, hallucinated

    batch = tokenize_batch(contexts, responses, tokenizer)
    with torch.no_grad():
        out = model(**batch, labels=labels)

    print(f"  Logits shape:   {out['logits'].shape}")
    print(f"  Probabilities:  {out['probabilities'].numpy().round(3)}")
    print(f"  Loss:           {out['loss'].item():.4f}")
    print(f"  Trainable params: {count_parameters(model):,}")
    print("[DONE] Model sanity check passed.")
