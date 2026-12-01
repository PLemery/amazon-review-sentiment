"""Tests for DistilBERT batching (fine-tuning itself is too slow for a unit test)."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from transformers import DistilBertConfig, DistilBertForSequenceClassification

from scripts.train_distilbert import MAX_TOKENS, batches, tokenizer
from src.distilbert_pipeline import DistilBertPipeline
from src.model_service import ModelSpec, predict_review


class DistilBertBatchTests(unittest.TestCase):
    def test_batches_have_matching_tokens_labels_and_padding_mask(self):
        texts = ["great"] * 19 + ["this coffee was stale, tasteless, and arrived late"]
        labels = np.array([2] * 19 + [0])
        all_batches = list(batches(texts, labels))

        self.assertEqual([len(y) for _, y in all_batches], [16, 4])
        tokens, y = all_batches[-1]
        self.assertEqual(tokens["input_ids"].shape, tokens["attention_mask"].shape)
        self.assertEqual(y.tolist(), [2, 2, 2, 0])
        self.assertEqual(tokens["attention_mask"][0, -1].item(), 0)  # short review is padded
        self.assertEqual(tokens["attention_mask"][-1].min().item(), 1)  # longest review has no padding

    def test_long_reviews_are_cut_to_max_tokens(self):
        tokens, _ = next(batches(["delicious " * 1000], np.array([2])))
        self.assertEqual(tokens["input_ids"].shape[1], MAX_TOKENS)


class DistilBertPipelineTests(unittest.TestCase):
    def test_app_can_use_a_saved_pipeline(self):
        tiny = DistilBertForSequenceClassification(DistilBertConfig(n_layers=1, dim=32, hidden_dim=64, n_heads=2, num_labels=3))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "distilbert.joblib"
            joblib.dump(DistilBertPipeline(tiny, tokenizer), path)
            pipeline = joblib.load(path)
        spec = ModelSpec("distilbert", "DistilBERT", Path("models/distilbert.joblib"), "tokens", "", {})
        prediction = predict_review(pipeline, spec, "great tasty coffee " * 300)  # long review gets cut, not an error
        self.assertIn(prediction.label, {"Negative", "Neutral", "Positive"})
        self.assertAlmostEqual(sum(prediction.probabilities.values()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
