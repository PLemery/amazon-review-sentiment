"""Group Sparkle's Streamlit frontend for Amazon food review sentiment."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.model_service import ModelSpec, Prediction, load_registry, predict_review
from src.model_artifacts import ensure_model_artifact


ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / "config" / "model_registry.json"
METRICS = ROOT / "report" / "model_metrics.json"
EXAMPLES = {
    "Positive": "The coffee tastes fresh and delicious. I'd definitely order it again.",
    "Negative": "These crackers were stale and tasted awful. I threw the rest away.",
    "Mixed": "I wanted to love these chips. The flavor is good but they were mostly broken crumbs.",
}
DATASET_COUNTS = {"Positive": 39082, "Neutral": 3734, "Negative": 7184}
METRIC_COLUMNS = {
    "model": "Model",
    "macro_f1": "Macro F1",
    "accuracy": "Accuracy",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "training_seconds": "Train (s)",
}
SHORT_MODEL_NAMES = {
    "Majority-Class Baseline": "Majority baseline",
    "Multinomial Naive Bayes (BoW)": "Naive Bayes",
    "Logistic Regression (TF-IDF)": "Logistic regression",
    "Feedforward Neural Network (TF-IDF)": "Feedforward NN",
    "DistilBERT (Fine-Tuned)": "DistilBERT",
}

st.set_page_config(page_title="Group Sparkle | Sentiment Lab", layout="wide")
st.html(ROOT / "assets" / "app.css")


@st.cache_resource(show_spinner=False)
def load_pipeline(artifact_path: str, modified_ns: int):
    """Cache a trusted teammate-generated joblib pipeline until its file changes."""
    return joblib.load(artifact_path)


def model_states(specs: list[ModelSpec]):
    loaded = []
    unavailable = []
    for spec in specs:
        if not spec.artifact_path.is_file():
            try:
                ensure_model_artifact(spec.artifact_path)
            except Exception as exc:
                unavailable.append(
                    (spec, f"Verified model download failed: {type(exc).__name__}: {exc}")
                )
                continue
        if not spec.artifact_path.is_file():
            unavailable.append(
                (spec, "Optional model not published as a hosted artifact")
            )
            continue
        try:
            model = load_pipeline(str(spec.artifact_path), spec.artifact_path.stat().st_mtime_ns)
            if not callable(getattr(model, "predict", None)):
                raise TypeError("Artifact does not expose predict([text])")
            loaded.append((spec, model))
        except Exception as exc:
            unavailable.append((spec, f"Unable to load model: {exc}"))
    return loaded, unavailable


def clear_analysis() -> None:
    st.session_state.pop("analysis", None)


def use_example(review: str) -> None:
    st.session_state.review = review
    clear_analysis()


def render_prediction(spec: ModelSpec, result: Prediction | str) -> None:
    with st.container(key=f"prediction-{spec.id}", gap="small"):
        st.markdown(f"**{SHORT_MODEL_NAMES.get(spec.name, spec.name)}**")
        st.caption(spec.feature)
        if isinstance(result, str):
            st.error("This model couldn’t analyze the review. Try submitting it again.")
            with st.expander("Error details"):
                st.text(result)
            return

        sentiment = result.label.lower()
        confidence = "" if result.confidence is None else (
            f'<span class="prediction-probability">{result.confidence:.1%} '
            '<span>estimated probability</span></span>'
        )
        st.html(
            f'<div class="prediction-outcome">'
            f'<strong class="sentiment sentiment-{sentiment}">{escape(result.label)}</strong>'
            f'{confidence}</div>'
        )
        if result.probabilities:
            with st.expander("Class probabilities"):
                st.markdown("  \n".join(
                    f"{label} · {probability:.1%}"
                    for label, probability in result.probabilities.items()
                ))


def render_analyzer(specs, ready, pending) -> None:
    analysis_workspace = st.container(border=True, key="analysis-workspace")
    with analysis_workspace:
        composer, output = st.columns([1.12, 1], gap="medium")

    with composer, st.container(key="review-panel", gap="small"):
        st.subheader("Review input")
        review = st.text_area(
            "Review text",
            key="review",
            height=180,
            placeholder="Paste or type a food review…",
            on_change=clear_analysis,
        )
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.html('<span class="sample-label">Use a sample</span>', width="content")
            for label, example in EXAMPLES.items():
                st.button(label, key=f"example-{label}", on_click=use_example, args=(example,))

        submitted = st.button("Analyze sentiment", type="primary", disabled=not ready)
        if submitted and not review.strip():
            st.warning("Enter review text to analyze.")

    with output, st.container(key="results-panel", gap="small"):
        st.subheader("Model predictions")
        st.html(
            f'<div class="readiness">Models ready <strong>{len(ready)} / {len(specs)}</strong></div>'
        )
        if submitted and review.strip():
            predictions = {}
            with st.spinner("Analyzing review…"):
                for spec, pipeline in ready:
                    try:
                        predictions[spec.id] = predict_review(pipeline, spec, review)
                    except Exception as exc:
                        predictions[spec.id] = str(exc)
            st.session_state.analysis = predictions

        predictions = st.session_state.get("analysis", {})
        if not ready:
            st.warning("Predictions are unavailable. Check model availability in the About tab.")
            st.button("Retry loading models")
        else:
            if len(ready) == 1:
                st.info("One trained model is available.")
            if not predictions:
                st.html(
                    '<div class="results-empty"><strong>Waiting for a review</strong>'
                    '<p>Analyze a review to see how each model classifies it.</p></div>'
                )
            visible = [spec for spec, _ in ready if spec.id in predictions]
            if visible:
                with st.container(key="results-grid"):
                    columns = st.columns(min(2, len(visible)))
                    for index, spec in enumerate(visible):
                        with columns[index % len(columns)]:
                            render_prediction(spec, predictions[spec.id])

    if pending:
        with st.expander("Model availability", key="analyzer-model-availability"):
            render_model_availability(ready, pending)


def render_model_availability(ready, pending) -> None:
    for spec, _ in ready:
        st.markdown(f"**{spec.name}** · Ready")
    for spec, message in pending:
        st.markdown(f"**{spec.name}** · Unavailable")
        st.caption(message)
    if not ready:
        st.caption("The hosted app normally loads four trained pipelines from the team’s checksum-verified GitHub release.")


def render_bars(rows: list[tuple[str, float, str, str]]) -> None:
    items = []
    for name, fraction, label, tone in rows:
        percent = max(0.0, min(fraction, 1.0)) * 100
        items.append(
            f'<li class="comparison-row"><span>{escape(name)}</span><strong>{escape(label)}</strong>'
            f'<div class="comparison-track" aria-hidden="true">'
            f'<span class="bar-{tone}" style="width:{percent:.2f}%"></span></div></li>'
        )
    st.html(f'<ul class="comparison-bars">{"".join(items)}</ul>')


def render_evaluation() -> None:
    evaluation, dataset = st.columns([1.12, 1], gap="medium")
    results = None
    with evaluation, st.container(key="evaluation-panel"):
        st.subheader("Macro F1 by model")
        try:
            metrics = json.loads(METRICS.read_text(encoding="utf-8"))
            results = pd.DataFrame(metrics["models"]).reindex(columns=list(METRIC_COLUMNS))
            results = results.dropna(subset=["model"])
            for column in list(METRIC_COLUMNS)[1:]:
                results[column] = pd.to_numeric(results[column], errors="coerce")
            results = results.sort_values("macro_f1", ascending=False)
            ranked = results.dropna(subset=["macro_f1"])
        except FileNotFoundError:
            st.info("Evaluation results haven’t been published yet.")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            results = None
            st.error("Evaluation results couldn’t be loaded.")
            with st.expander("Error details"):
                st.text(str(exc))
        else:
            if ranked.empty:
                st.info("Macro F1 scores are unavailable.")
            else:
                st.caption("Held-out performance with equal weight for each sentiment class.")
                render_bars([
                    (
                        SHORT_MODEL_NAMES.get(row.model, row.model),
                        row.macro_f1,
                        f"{row.macro_f1:.2%}",
                        "leader" if index == 0 else "model",
                    )
                    for index, row in enumerate(ranked.itertuples(index=False))
                ])

    with dataset, st.container(key="dataset-panel"):
        st.subheader("Dataset overview")
        total = sum(DATASET_COUNTS.values())
        st.caption(f"{total:,} Amazon food reviews sampled with seed 49.")
        render_bars([
            (label, count / total, f"{count:,} · {count / total:.1%}", label.lower())
            for label, count in DATASET_COUNTS.items()
        ])

    if results is not None and not results.empty:
        st.divider()
        st.subheader("Model evaluation")
        test_rows = metrics.get("test_rows")
        st.caption(
            f"Shared test set of {test_rows:,} reviews. Training times depend on hardware."
            if isinstance(test_rows, int) else "Shared test set. Training times depend on hardware."
        )
        st.dataframe(
            results,
            hide_index=True,
            width="stretch",
            column_config={
                "model": st.column_config.TextColumn("Model", width=285),
                **{
                    field: st.column_config.NumberColumn(METRIC_COLUMNS[field], format="percent")
                    for field in ("macro_f1", "accuracy", "macro_precision", "macro_recall")
                },
                "training_seconds": st.column_config.NumberColumn("Train (s)", format="%.2f"),
            },
        )


def main() -> None:
    with st.container(key="lab-heading", gap="small"):
        st.caption("Group Sparkle / CSE 3521")
        st.title("Amazon Review Sentiment Lab", anchor=False)
        st.markdown("Compare the sentiment of a food review across trained models.")

    try:
        specs = load_registry(REGISTRY, ROOT)
        ready, pending = model_states(specs)
    except (OSError, ValueError) as exc:
        specs, ready, pending = [], [], []
        st.error("Model configuration couldn’t be loaded.")
        with st.expander("Error details"):
            st.text(str(exc))

    analyze_tab, comparison_tab, about_tab = st.tabs(
        ["Analyze a review", "Dataset & model results", "About"]
    )
    with analyze_tab:
        render_analyzer(specs, ready, pending)
    with comparison_tab:
        render_evaluation()
    with about_tab:
        st.subheader("How the models read reviews")
        st.markdown(
            "**Naive Bayes** uses counts of terms and short phrases. **Logistic regression** and the "
            "**feedforward network** use TF-IDF to give more weight to distinctive terms. "
            "**DistilBERT**, also served live, uses context and word order."
        )
        st.subheader("Sentiment labels")
        st.markdown("**Positive** · 4–5 stars  \n**Neutral** · 3 stars  \n**Negative** · 1–2 stars")
        st.subheader("Model availability")
        render_model_availability(ready, pending)


main()
