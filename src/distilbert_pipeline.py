"""Run the fine-tuned DistilBERT in the app with PyTorch on the CPU."""

from __future__ import annotations

import numpy as np
import torch

from src.text_preprocessing import clean_text

MAX_TOKENS = 256  # 94% of training reviews fit completely
KEEP = (MAX_TOKENS - 2) // 2  # longer reviews keep their first and last 127 tokens (people often sum up at the end)


def encode(tokenizer, texts):
    """Token ids per review: cleaned like the other models, long reviews cut to their start and end."""
    ids = tokenizer([clean_text(t) for t in texts], add_special_tokens=False)["input_ids"]
    return [[tokenizer.cls_token_id] + (x[:KEEP] + x[-KEEP:] if len(x) > 2 * KEEP else x) + [tokenizer.sep_token_id]
            for x in ids]


class DistilBertPipeline:
    """Tokenizer + fine-tuned model. Same predict/predict_proba/classes_ as the other app models."""

    def __init__(self, model, tokenizer):
        self.model = model.cpu().eval()
        self.tokenizer = tokenizer
        self.classes_ = np.array(["Negative", "Neutral", "Positive"])

    def predict_proba(self, texts):
        tokens = self.tokenizer.pad({"input_ids": encode(self.tokenizer, list(texts))}, return_tensors="pt")
        with torch.no_grad():
            return torch.softmax(self.model(**tokens).logits, dim=1).numpy()

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]
