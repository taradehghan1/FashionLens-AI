"""
sentiment_analysis.py
---------------------
LLM-based classification of customer reviews.

* Only a sample of reviews is analysed (cost control), sent in batches.
* Only review id + text are sent to the API - no age or other personal data.
* The model's sentiment is compared with a simple rating-based label
  (4-5 stars = Positive, 3 = Neutral, 1-2 = Negative). The agreement rate is
  an automatic, objective check of the LLM output.
"""

from __future__ import annotations

import json
import re

import pandas as pd

import config
from ai_analyst import LLMClient
from data_analysis import rating_to_label
from prompts import sentiment_batch_prompt

VALID_SENTIMENTS = {"Positive", "Negative", "Neutral"}


def sample_reviews(df: pd.DataFrame, n: int = 60, seed: int = 7) -> pd.DataFrame:
    """Random sample of reviews that actually contain text."""
    if "review_text" not in df.columns:
        raise ValueError("The dataset has no 'review_text' column.")
    with_text = df[df["review_text"].notna() & (df["review_text"].str.len() > 0)]
    if with_text.empty:
        raise ValueError("No reviews with text were found.")
    return with_text.sample(n=min(n, len(with_text)), random_state=seed).reset_index(names="review_id")


def parse_json_array(text: str) -> list[dict]:
    """Extract a JSON array from a model response (tolerates ```json fences)."""
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]


def classify_reviews(df: pd.DataFrame, client: LLMClient, n: int = 60,
                     batch_size: int | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Classify a sample of reviews. Returns (results dataframe, error messages)."""
    batch_size = batch_size or config.SENTIMENT_BATCH_SIZE
    sample = sample_reviews(df, n)
    errors: list[str] = []
    rows: list[dict] = []
    for start in range(0, len(sample), batch_size):
        batch = sample.iloc[start:start + batch_size]
        payload = json.dumps(
            [{"id": int(r.review_id), "text": str(r.review_text)[:600]} for r in batch.itertuples()],
            ensure_ascii=False,
        )
        result = client.generate(sentiment_batch_prompt(payload), json_output=True)
        if not result.ok:
            errors.append(result.error or "Demo mode - no API key.")
            break
        parsed = parse_json_array(result.text)
        if not parsed:
            errors.append(f"Batch starting at {start}: response was not valid JSON.")
        rows.extend(parsed)

    if not rows:
        return pd.DataFrame(), errors
    llm = pd.DataFrame(rows).rename(columns={"id": "review_id"})
    llm = llm[llm["sentiment"].isin(VALID_SENTIMENTS)]
    merged = sample.merge(llm, on="review_id", how="inner")
    if "rating" in merged.columns:
        merged["rating_label"] = merged["rating"].apply(rating_to_label)
        merged["agrees_with_rating"] = merged["sentiment"] == merged["rating_label"]
    keep = [c for c in ("review_id", "review_text", "rating", "class_name", "sentiment", "themes",
                        "complaint", "rating_label", "agrees_with_rating") if c in merged.columns]
    return merged[keep], errors


def summarise_sentiment(results: pd.DataFrame) -> dict:
    """Counts, theme frequencies and agreement with ratings."""
    if results.empty:
        return {}
    themes = results["themes"].explode().dropna() if "themes" in results else pd.Series(dtype=str)
    neg = results[results["sentiment"] == "Negative"]
    summary = {
        "reviews_analysed": int(len(results)),
        "sentiment_counts": results["sentiment"].value_counts().to_dict(),
        "top_themes": themes.value_counts().head(8).to_dict(),
        "themes_in_negative_reviews": neg["themes"].explode().dropna().value_counts().head(5).to_dict()
        if "themes" in neg else {},
        "example_complaints": neg["complaint"].dropna().head(5).tolist() if "complaint" in neg else [],
    }
    if "agrees_with_rating" in results:
        summary["agreement_with_star_rating_pct"] = round(float(results["agrees_with_rating"].mean() * 100), 1)
    return summary


def sentiment_context(summary: dict) -> str:
    """Short text version of the summary for the report prompt."""
    if not summary:
        return ""
    return (f"Sample of {summary['reviews_analysed']} reviews (not necessarily representative). "
            f"Sentiment counts: {summary['sentiment_counts']}. Top themes: {summary['top_themes']}. "
            f"Themes in negative reviews: {summary['themes_in_negative_reviews']}. "
            f"Agreement with star ratings: {summary.get('agreement_with_star_rating_pct')}%.")
