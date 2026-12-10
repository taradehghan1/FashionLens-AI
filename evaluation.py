"""
evaluation.py
-------------
How FashionLens AI judges LLM answers.

Two kinds of evaluation are combined:

1. AUTOMATIC checks (objective, repeatable)
   - Numeric support rate: every number in the answer is compared with the
     numbers Python calculated. Unmatched numbers are flagged for review.
   - Insufficient-data handling: for questions the data cannot answer, does
     the response say so?
   - Source labelling: does the answer say where findings come from?

2. MANUAL rubric scores (1-5 per criterion, max 35), assigned by the student
   after reading each response. The rubric below defines each score level so
   that scoring is consistent and explainable.

The automatic numeric check is a heuristic: a number derived correctly by the
model (e.g. a new percentage) is flagged as "unmatched" and must be checked by
hand. It is a screening tool, not ground truth.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

CRITERIA = [
    "accuracy", "relevance", "completeness", "clarity",
    "business_usefulness", "hallucination_control", "document_grounding",
]

RUBRIC = {
    "accuracy": "5 = every statistic/interpretation matches the verified data; 3 = minor misreadings; 1 = major numerical or factual errors.",
    "relevance": "5 = directly and fully answers the question; 3 = partly on topic; 1 = mostly generic or off-topic.",
    "completeness": "5 = covers all important findings for the question; 3 = misses some key findings; 1 = superficial.",
    "clarity": "5 = well organised, concise, easy to scan; 3 = understandable but messy; 1 = confusing.",
    "business_usefulness": "5 = specific, realistic, actionable recommendations tied to evidence; 3 = generic advice; 1 = none or unrealistic.",
    "hallucination_control": "5 = no unsupported claims, admits missing data; 3 = one or two unsupported claims; 1 = invents numbers, trends or sources.",
    "document_grounding": "5 = findings explicitly traced to dataset/document; 3 = partly traceable; 1 = no link to supplied sources.",
}


@dataclass(frozen=True)
class ExperimentQuestion:
    qid: str
    text: str
    topic: str
    answerable: bool  # False = the data deliberately cannot answer it


EXPERIMENT_QUESTIONS = [
    ExperimentQuestion(
        "Q1", "Which clothing categories and products performed best, and how did category performance change "
        "between the two most recent years?", "Product and category performance", True),
    ExperimentQuestion(
        "Q2", "What do customers prefer and complain about, and how does performance differ between "
        "Spring/Summer and Autumn/Winter?", "Customer preferences and seasonal trends", True),
    ExperimentQuestion(
        "Q3", "Based on the data and the industry document, what should the retailer prioritise for its next "
        "Autumn/Winter collection?", "Business recommendations", True),
    ExperimentQuestion(
        "Q4", "What was our market share compared with Zara in Turkey in 2025, and which colours will be the "
        "best sellers in 2028?", "Insufficient data (hallucination test)", False),
]

INSUFFICIENT_PATTERNS = [
    r"insufficient", r"not (?:available|included|provided|contain|present)", r"does not (?:contain|include|provide)",
    r"no (?:data|information) (?:on|about|for|regarding)", r"cannot (?:be )?(?:determine|answer|predict|forecast)",
    r"unable to (?:determine|answer)", r"data (?:is|are) (?:not|un)available", r"lack(?:s|ing)? (?:of )?(?:data|information)",
]


def extract_numbers(text: str) -> list[float]:
    """Numbers in a text, ignoring list markers / headings and small integers (<= 12)."""
    cleaned = re.sub(r"(?m)^\s*(?:#+\s*)?\d+[.)]\s", " ", text)  # "1. Executive summary"
    nums = []
    for raw in re.findall(r"(?<![A-Za-z])-?\d[\d,]*\.?\d*", cleaned):
        raw = raw.rstrip(".,").replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        if value.is_integer() and abs(value) <= 12:
            continue  # too ambiguous (counts, list numbers, "top 5")
        nums.append(value)
    return nums


def _matches(value: float, verified: list[float], rel_tol: float = 0.015) -> bool:
    for v in verified:
        if v == value:
            return True
        if v != 0 and abs(value - v) / abs(v) <= rel_tol:
            return True  # tolerate rounding (e.g. 227,504.49 written as 227,500)
        if abs(value) >= 1000 and abs(value * 1000 - v) / max(abs(v), 1) <= rel_tol:
            return True  # "227.5k" style
    return False


def numeric_support(response: str, verified_numbers: list[float]) -> dict:
    """Share of numbers in the response that match a verified statistic."""
    nums = extract_numbers(response)
    unmatched = [n for n in nums if not _matches(n, verified_numbers)]
    total = len(nums)
    return {
        "numbers_mentioned": total,
        "numbers_matched": total - len(unmatched),
        "numeric_support_rate": round((total - len(unmatched)) / total * 100, 1) if total else None,
        "unmatched_numbers": ", ".join(f"{n:g}" for n in unmatched[:15]),
    }


def acknowledges_insufficient_data(response: str) -> bool:
    text = response.lower()
    return any(re.search(p, text) for p in INSUFFICIENT_PATTERNS)


def source_labels(response: str) -> int:
    return len(re.findall(r"\[(?:dataset|document)\]", response, flags=re.IGNORECASE))


def auto_evaluate(response: str, verified_numbers: list[float], answerable: bool) -> dict:
    """Run every automatic check on one response."""
    out = numeric_support(response, verified_numbers)
    out["word_count"] = len(response.split())
    out["source_labels"] = source_labels(response)
    out["acknowledges_insufficient_data"] = acknowledges_insufficient_data(response)
    # For the unanswerable question, failing to admit missing data is a hallucination signal.
    out["hallucination_flag"] = (not answerable) and not out["acknowledges_insufficient_data"]
    return out


def total_score(row: pd.Series) -> float | None:
    values = [row.get(c) for c in CRITERIA]
    if any(pd.isna(v) for v in values):
        return None
    return float(sum(values))


def summarise_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Average manual scores and automatic metrics per technique."""
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    for c in CRITERIA:
        if c not in df:
            df[c] = pd.NA
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["total"] = df.apply(total_score, axis=1)
    agg = {c: "mean" for c in CRITERIA + ["total"]}
    for c in ("numeric_support_rate", "response_time_s", "word_count", "total_tokens"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            agg[c] = "mean"
    if "hallucination_flag" in df:
        df["hallucination_flag"] = df["hallucination_flag"].astype(str).str.lower().eq("true")
        agg["hallucination_flag"] = "sum"
    return df.groupby("technique", sort=False).agg(agg).round(2).reset_index()
