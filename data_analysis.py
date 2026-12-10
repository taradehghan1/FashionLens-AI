"""
data_analysis.py
----------------
All numerical calculations of FashionLens AI.

Design rule: Python computes every number, the LLM only interprets them.
The functions return plain dictionaries / dataframes, and
`build_data_context()` turns them into a compact text block that is injected
into prompts. The same numbers are used later to automatically verify the
numeric claims an LLM makes (see evaluation.py).
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def _has(df: pd.DataFrame, *cols: str) -> bool:
    return all(c in df.columns for c in cols)


def _measure(df: pd.DataFrame) -> str:
    """Revenue is the preferred performance measure, otherwise units sold."""
    return "revenue" if "revenue" in df.columns else "units_sold"


def group_performance(df: pd.DataFrame, by: str, top_n: int | None = None) -> pd.DataFrame:
    """Units, revenue, rating and share per group (category, colour, ...)."""
    if df.empty or by not in df.columns:
        return pd.DataFrame()
    agg: dict[str, Any] = {}
    if "units_sold" in df.columns:
        agg["units_sold"] = ("units_sold", "sum")
    if "revenue" in df.columns:
        agg["revenue"] = ("revenue", "sum")
    if "rating" in df.columns:
        agg["avg_rating"] = ("rating", "mean")
    if not agg:
        agg["records"] = (by, "size")
    out = df.groupby(by, dropna=True).agg(**agg)
    sort_col = "revenue" if "revenue" in out else ("units_sold" if "units_sold" in out else out.columns[0])
    out = out.sort_values(sort_col, ascending=False)
    out["share_pct"] = (out[sort_col] / out[sort_col].sum() * 100).round(1)
    if "avg_rating" in out:
        out["avg_rating"] = out["avg_rating"].round(2)
    out = out.round(2).reset_index()
    return out.head(top_n) if top_n else out


def kpis(df: pd.DataFrame) -> dict[str, float]:
    """Headline numbers for the overview page."""
    result: dict[str, float] = {"records": float(len(df))}
    if "units_sold" in df.columns:
        result["total_units"] = float(df["units_sold"].sum())
    if "revenue" in df.columns:
        result["total_revenue"] = round(float(df["revenue"].sum()), 2)
    if "rating" in df.columns:
        result["avg_rating"] = round(float(df["rating"].mean()), 2)
    if "product_id" in df.columns:
        result["products"] = float(df["product_id"].nunique())
    return result


def monthly_trend(df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Measure per month (optionally split by a column)."""
    if df.empty or "date" not in df.columns or df["date"].isna().all():
        return pd.DataFrame()
    m = _measure(df)
    keys = [pd.Grouper(key="date", freq="MS")] + ([by] if by else [])
    return df.groupby(keys)[m].sum().reset_index()


def period_growth(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Growth between the last two complete years in the data, per group.

    Only valid for data that contains dates; otherwise an empty frame is
    returned, and the analysis must be described as popularity analysis.
    """
    if df.empty or "date" not in df.columns or by not in df.columns:
        return pd.DataFrame()
    years = sorted(df["date"].dropna().dt.year.unique())
    if len(years) < 2:
        return pd.DataFrame()
    y0, y1 = years[-2], years[-1]
    m = _measure(df)
    pivot = (
        df[df["date"].dt.year.isin([y0, y1])]
        .groupby([by, df["date"].dt.year])[m]
        .sum()
        .unstack(fill_value=0)
    )
    pivot.columns = [str(c) for c in pivot.columns]
    pivot["growth_pct"] = ((pivot[str(y1)] - pivot[str(y0)]) / pivot[str(y0)].replace(0, pd.NA) * 100).astype(float).round(1)
    return pivot.sort_values("growth_pct", ascending=False).reset_index()


def season_split(df: pd.DataFrame, by: str = "category") -> pd.DataFrame:
    """Share of each group's measure sold in each season."""
    if not _has(df, "season", by):
        return pd.DataFrame()
    m = _measure(df)
    t = df.groupby([by, "season"])[m].sum().unstack(fill_value=0)
    t = (t.div(t.sum(axis=1), axis=0) * 100).round(1)
    return t.reset_index()


def product_ranking(df: pd.DataFrame, n: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Top and bottom products by revenue (or units)."""
    if "product_name" not in df.columns:
        return pd.DataFrame(), pd.DataFrame()
    perf = group_performance(df, "product_name")
    return perf.head(n), perf.tail(n).iloc[::-1]


# --------------------------------------------------------------------------
# Review statistics
# --------------------------------------------------------------------------
def rating_to_label(rating: float) -> str:
    """Simple rating-based sentiment label used as a reference point."""
    if pd.isna(rating):
        return "Unknown"
    return "Positive" if rating >= 4 else ("Neutral" if rating == 3 else "Negative")


def review_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Descriptive statistics for a customer review dataset."""
    out: dict[str, Any] = {"reviews": len(df)}
    if df.empty:
        return out
    if "rating" in df.columns:
        out["avg_rating"] = round(float(df["rating"].mean()), 2)
        dist = df["rating"].value_counts().sort_index()
        out["rating_distribution"] = {int(k): int(v) for k, v in dist.items()}
        labels = df["rating"].apply(rating_to_label).value_counts(normalize=True) * 100
        out["rating_based_sentiment_pct"] = {k: round(float(v), 1) for k, v in labels.items()}
    if "recommended_ind" in df.columns:
        out["recommend_rate_pct"] = round(float(df["recommended_ind"].mean() * 100), 1)
    for col in ("class_name", "department_name"):
        if col in df.columns and "rating" in df.columns:
            g = df.groupby(col)["rating"].agg(["count", "mean"]).round(2)
            g = g[g["count"] >= 5].sort_values("mean", ascending=False)
            out[f"rating_by_{col}"] = g.reset_index().to_dict("records")
    return out


# --------------------------------------------------------------------------
# Context for the LLM
# --------------------------------------------------------------------------
def _table(df: pd.DataFrame, max_rows: int = 10) -> str:
    if df is None or df.empty:
        return "(not available)"
    return df.head(max_rows).to_string(index=False)


def build_data_context(sales: pd.DataFrame | None, reviews: pd.DataFrame | None, synthetic: bool = False) -> str:
    """Compact, verified statistics that are injected into every prompt."""
    parts: list[str] = []
    if synthetic:
        parts.append("NOTE: The datasets are SYNTHETIC demonstration data, not real market data.")
    if sales is not None and not sales.empty:
        k = kpis(sales)
        parts.append("## SALES DATASET - verified statistics (calculated with Python)")
        if "date" in sales.columns and sales["date"].notna().any():
            parts.append(f"Period covered: {sales['date'].min():%Y-%m} to {sales['date'].max():%Y-%m}")
        parts.append(", ".join(
            f"{key}: {val:,.0f}" if float(val).is_integer() else f"{key}: {val:,.2f}" for key, val in k.items()
        ))
        for col in ("category", "color", "style"):
            if col in sales.columns:
                parts.append(f"\n### Performance by {col}\n{_table(group_performance(sales, col))}")
        for col in ("category", "color", "style"):
            g = period_growth(sales, col)
            if not g.empty:
                parts.append(f"\n### Year-over-year growth by {col}\n{_table(g)}")
        s = season_split(sales, "category")
        if not s.empty:
            parts.append(f"\n### Season share of revenue by category (%)\n{_table(s)}")
        top, bottom = product_ranking(sales, 5)
        if not top.empty:
            parts.append(f"\n### Top 5 products\n{_table(top)}\n\n### Bottom 5 products\n{_table(bottom)}")
    if reviews is not None and not reviews.empty:
        r = review_summary(reviews)
        parts.append("\n## CUSTOMER REVIEW DATASET - verified statistics")
        parts.append(f"Reviews: {r['reviews']}, average rating: {r.get('avg_rating')}, "
                     f"recommend rate: {r.get('recommend_rate_pct')}%")
        parts.append(f"Rating distribution (stars: count): {r.get('rating_distribution')}")
        parts.append(f"Rating-based sentiment (%): {r.get('rating_based_sentiment_pct')}")
        if r.get("rating_by_class_name"):
            parts.append("\n### Average rating by product class\n"
                         + _table(pd.DataFrame(r["rating_by_class_name"])))
    if not parts:
        return "No dataset was provided."
    return "\n".join(parts)


def collect_verified_numbers(sales: pd.DataFrame | None, reviews: pd.DataFrame | None) -> list[float]:
    """Every number that appears in the verified context (used by evaluation)."""
    import re

    text = build_data_context(sales, reviews)
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", text)]
