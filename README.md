# Amazon Food Review Sentiment Analysis

We compare classical machine learning and deep learning models for classifying Amazon food reviews as positive, neutral, or negative, and serve all of them side by side in a live Streamlit app.

**Live app:** https://amazon-review-sentiment-demo.streamlit.app/

> **About this repo:** This is Parker Lemery's copy of a team project built by Group Sparkle for CSE 3521 (Introduction to Artificial Intelligence) at The Ohio State University, taught by Dr. Thomas Torku. The original team repository is [kadhirshankar/group-sparkle-amazon-reviews](https://github.com/kadhirshankar/group-sparkle-amazon-reviews), and the full commit history is kept here, so each teammate's work stays credited to them. My role was Deep Learning Engineer: I built the feedforward neural network and fine-tuned DistilBERT.

## Team

| Member | Role |
| --- | --- |
| Adam Spacone | Analyst/Writer |
| Alex Kull | Classical ML Engineer |
| Hrushi Murukuti | Project Lead |
| Kaedon Moore | Data Engineer |
| Parker Lemery | Deep Learning Engineer |
| Kadhir Shankar | App Engineer |

## Dataset

[Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)

- Sample size: 50,000 reviews
- Sampling seed: 49
- Create the sample with `python scripts/prepare_data.py` (reproduces the instructor's seed-49 sample exactly from Kaggle's `Reviews.csv`).
- Dataset files are kept locally and are not uploaded to GitHub.

## Approach

- **Labels:** Negative (1–2 stars), neutral (3 stars), positive (4–5 stars)
- **Features:** Bag of Words and TF-IDF (classical models and the neural network); DistilBERT's own tokenizer
- **Models:** Naive Bayes, Logistic Regression, a feedforward neural network (PyTorch), and fine-tuned DistilBERT (Hugging Face)
- **App:** Streamlit, serving all four trained models

## Results

Held-out test set of 9,279 reviews (20% stratified split, seed 49). Macro F1 is the main metric because 78% of reviews are positive.

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Majority-class baseline | 78.14% | 0.2924 |
| Naive Bayes (Bag of Words) | 81.57% | 0.6301 |
| Logistic Regression (TF-IDF) | 79.74% | 0.6331 |
| Feedforward neural network (TF-IDF) | 86.42% | 0.6863 |
| DistilBERT (fine-tuned) | **89.46%** | **0.7508** |

The neural network and DistilBERT read each review's title plus its text; the other models read the text only. Full results are in `report/model_metrics.json`.

## Project Files

| File or folder | Purpose |
| --- | --- |
| `app.py` | Streamlit app |
| `requirements.txt` | Python dependencies |
| `data/` | Local data and instructions |
| `src/` | Project code |
| `scripts/` | Data and training scripts |
| `notebooks/` | Exploration and experiments |
| `models/` | Saved models |
| `report/` | Reports and figures |

## Run Locally

Requires Python 3.14.

```sh
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The trained models download automatically from a [GitHub release](https://github.com/PLemery/amazon-review-sentiment/releases/tag/m4-seed49-verified-v1) and are checked against pinned SHA-256 hashes before loading, so no dataset is needed to run the app.

## Retrain the Models

Place Kaggle's `Reviews.csv` in `data/`, install the training packages, then run:

```sh
python -m pip install -r requirements-training.txt
python scripts/prepare_data.py              # recreate the seed-49 sample
python scripts/train_m2_baselines.py        # Naive Bayes + Logistic Regression (seconds)
python scripts/train_neural_network.py      # feedforward neural network (~20 seconds)
python scripts/train_distilbert.py          # DistilBERT (~40 minutes on a Mac GPU)
```

Results go to `outputs/` and trained models to `models/`. All models use the same seed-49 split and 9,279-review test set. See [scripts/README.md](scripts/README.md) for details.

## Links

**Live app:** https://amazon-review-sentiment-demo.streamlit.app/ (Streamlit Community Cloud; serves all four trained models).

**Original team repo:** https://github.com/kadhirshankar/group-sparkle-amazon-reviews

**Deployment guide:** [docs/STREAMLIT_CLOUD_DEPLOYMENT.md](docs/STREAMLIT_CLOUD_DEPLOYMENT.md)
