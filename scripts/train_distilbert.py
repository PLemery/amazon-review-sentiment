"""Fine-tune pretrained DistilBERT (Hugging Face) on the review sentiment labels."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_neural_network import prepare_data, review_input, save_loss_curves, to_ints, tune_cutoffs  # noqa: E402
from src.text_preprocessing import clean_text  # noqa: E402
from src.training_utils import LABELS, calculate_metrics, save_confusion_matrix  # noqa: E402

MODEL_NAME = "distilbert-base-uncased"
MAX_TOKENS = 256  # 94% of training reviews fit completely
KEEP = (MAX_TOKENS - 2) // 2  # longer reviews keep their first and last 127 tokens (people often sum up at the end)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"  # Mac GPU if available


def batches(texts, labels, batch_size=16, shuffle=False):
    """Yield (tokens, labels) one batch at a time, padded only to the longest review in the batch."""
    texts = [clean_text(t) for t in texts]  # same HTML removal / "isn't" -> "is not" as the other models
    order = np.random.permutation(len(labels)) if shuffle else np.arange(len(labels))
    for start in range(0, len(labels), batch_size):
        rows = order[start:start + batch_size]
        ids = tokenizer([texts[i] for i in rows], add_special_tokens=False)["input_ids"]
        ids = [[tokenizer.cls_token_id] + (x[:KEEP] + x[-KEEP:] if len(x) > 2 * KEEP else x) + [tokenizer.sep_token_id]
               for x in ids]
        tokens = tokenizer.pad({"input_ids": ids}, return_tensors="pt")
        yield tokens, torch.tensor(labels[rows])


def focal_loss(logits, y, weight, gamma=2.0):
    """Class-weighted cross-entropy that also turns down the loss on reviews the model already gets right."""
    log_p = torch.log_softmax(logits, dim=1).gather(1, y[:, None]).squeeze(1)
    return (-weight[y] * (1 - log_p.exp()) ** gamma * log_p).mean()


def evaluate(model, texts, labels, loss_fn):
    """Average loss and raw class scores (logits), with dropout off and no gradients."""
    model.eval()
    total_loss, scores = 0.0, []
    with torch.no_grad():
        for tokens, y in batches(texts, labels, batch_size=64):
            logits = model(**tokens.to(DEVICE)).logits
            total_loss += loss_fn(logits, y.to(DEVICE)).item() * len(y)
            scores.append(logits.float().cpu().numpy())
    return total_loss / len(labels), np.concatenate(scores)


def train_model(train_texts, y_train, val_texts, y_val, lr=2e-5, epochs=3):
    """Fine-tune all of DistilBERT; keep the epoch with the best validation macro F1."""
    torch.manual_seed(49)
    np.random.seed(49)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3).to(DEVICE)
    class_weights = len(y_train) / (3 * np.bincount(y_train))  # same as Model A and the baselines
    weight = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)
    loss_fn = lambda logits, y: focal_loss(logits, y, weight)  # noqa: E731  (beat plain weighting on validation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    steps = epochs * -(-len(y_train) // 16)  # total batches
    # learning rate warms up over the first 6% of batches, then shrinks steadily to 0
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)

    history, best_f1, best_state = [], -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for step, (tokens, y) in enumerate(batches(train_texts, y_train, shuffle=True), start=1):
            y = y.to(DEVICE)
            logits = model(**tokens.to(DEVICE)).logits  # 1. forward pass
            loss = loss_fn(logits, y)                    # 2. how wrong were we?
            optimizer.zero_grad()                        # 3. clear last batch's gradients
            loss.backward()                              # 4. backpropagation through all 6 layers
            optimizer.step()                             # 5. update the weights
            scheduler.step()                             # 6. adjust the learning rate
            total_loss += loss.item() * len(y)
            if step % 200 == 0:
                print(f"  epoch {epoch}  batch {step}  running loss {total_loss / (step * 16):.4f}", flush=True)

        val_loss, val_scores = evaluate(model, val_texts, y_val, loss_fn)
        val_f1 = f1_score(y_val, val_scores.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": total_loss / len(y_train), "val_loss": val_loss, "val_macro_f1": val_f1})
        print(f"epoch {epoch}  train loss {history[-1]['train_loss']:.4f}  val loss {val_loss:.4f}  val macro F1 {val_f1:.4f}", flush=True)

        if val_f1 > best_f1:  # keep a CPU copy of the best epoch's weights
            best_f1 = val_f1
            best_state = {name: weight.detach().cpu().clone() for name, weight in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/group_sample_seed49.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/m4"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = "distilbert"

    train, val, test = prepare_data(args.data)  # same split and validation set as Model A
    started = time.perf_counter()
    val_texts = review_input(val).tolist()
    model, history = train_model(review_input(train).tolist(), to_ints(train), val_texts, to_ints(val))
    _, val_scores = evaluate(model, val_texts, to_ints(val), nn.CrossEntropyLoss())
    bonus = tune_cutoffs(val_scores, to_ints(val))
    with torch.no_grad():  # bake the cutoffs into the classifier's bias, so the saved model uses them
        model.classifier.bias += torch.tensor(bonus, dtype=torch.float32, device=DEVICE)
    print(f"Cutoff bonuses (Negative, Neutral, Positive): {bonus.round(1)}")
    seconds = time.perf_counter() - started

    _, test_scores = evaluate(model, review_input(test).tolist(), to_ints(test), nn.CrossEntropyLoss())
    test_predictions = test_scores.argmax(1)
    y_true = np.array(LABELS)[to_ints(test)]
    y_pred = np.array(LABELS)[test_predictions]

    metrics = calculate_metrics(name, y_true, y_pred, seconds)
    pd.DataFrame([metrics]).to_csv(args.output_dir / f"{name}_metrics.csv", index=False)
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(args.output_dir / f"{name}_class_report.csv")
    save_confusion_matrix(name, y_true, y_pred, args.output_dir, title="DistilBERT (fine-tuned) Confusion Matrix")
    save_loss_curves(history, args.output_dir, name, "DistilBERT (fine-tuned)", loss_name="Class-weighted focal loss")

    model.save_pretrained(args.models_dir / name)  # ~260 MB; not used by the app
    tokenizer.save_pretrained(args.models_dir / name)

    print(pd.DataFrame([metrics]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Artifacts written to {args.output_dir}; model saved to {args.models_dir / name}")


if __name__ == "__main__":
    main()
