"""
visualization.py
----------------
Plotly charts in the FashionLens AI visual style. Every function returns
`None` when the data needed for the chart is not available, so the dashboard
only shows charts that the dataset can actually support.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import data_analysis as da
from config import CHART_SEQUENCE, PALETTE

FONT = "Inter, Helvetica Neue, Arial, sans-serif"


def _style(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"family": "Georgia, serif", "size": 18, "color": PALETTE["charcoal"]}},
        font={"family": FONT, "color": PALETTE["charcoal"], "size": 13},
        paper_bgcolor=PALETTE["white"],
        plot_bgcolor=PALETTE["white"],
        height=height,
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
        legend={"title": None, "orientation": "h", "y": -0.18},
        colorway=CHART_SEQUENCE,
        hoverlabel={"bgcolor": PALETTE["white"], "font_family": FONT},
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["beige"])
    fig.update_yaxes(gridcolor=PALETTE["beige"], zeroline=False)
    return fig


def bar_by(df: pd.DataFrame, by: str, title: str, top_n: int = 10) -> go.Figure | None:
    perf = da.group_performance(df, by, top_n)
    if perf.empty:
        return None
    measure = "revenue" if "revenue" in perf else ("units_sold" if "units_sold" in perf else perf.columns[1])
    perf = perf.sort_values(measure)
    fig = px.bar(perf, x=measure, y=by, orientation="h", text="share_pct",
                 labels={measure: measure.replace("_", " ").title(), by: ""},
                 color_discrete_sequence=[PALETTE["burgundy"]])
    fig.update_traces(texttemplate="%{text}%", textposition="outside", cliponaxis=False)
    return _style(fig, title)


def monthly_line(df: pd.DataFrame, by: str | None = None, title: str = "Sales over time") -> go.Figure | None:
    t = da.monthly_trend(df, by)
    if t.empty:
        return None
    measure = t.columns[-1]
    fig = px.line(t, x="date", y=measure, color=by, markers=not by,
                  labels={"date": "Month", measure: measure.replace("_", " ").title()},
                  color_discrete_sequence=CHART_SEQUENCE)
    fig.update_traces(line={"width": 2.2})
    return _style(fig, title, 420)


def growth_bar(df: pd.DataFrame, by: str, title: str) -> go.Figure | None:
    g = da.period_growth(df, by)
    if g.empty:
        return None
    g = g.sort_values("growth_pct")
    colors = [PALETTE["burgundy"] if v >= 0 else PALETTE["taupe"] for v in g["growth_pct"]]
    fig = go.Figure(go.Bar(x=g["growth_pct"], y=g[by], orientation="h", marker_color=colors,
                           text=[f"{v:+.1f}%" for v in g["growth_pct"]], textposition="outside", cliponaxis=False))
    fig.update_xaxes(title="Year-over-year growth (%)")
    return _style(fig, title)


def season_stack(df: pd.DataFrame, by: str = "category") -> go.Figure | None:
    s = da.season_split(df, by)
    if s.empty:
        return None
    long = s.melt(id_vars=by, var_name="season", value_name="share")
    fig = px.bar(long, x="share", y=by, color="season", orientation="h",
                 labels={"share": "Share of sales (%)", by: ""},
                 color_discrete_sequence=[PALETTE["charcoal"], PALETTE["taupe"]])
    return _style(fig, f"Seasonal split by {by}")


def price_histogram(df: pd.DataFrame) -> go.Figure | None:
    if "price" not in df.columns:
        return None
    prices = df.drop_duplicates("product_id") if "product_id" in df.columns else df
    fig = px.histogram(prices, x="price", nbins=20, labels={"price": "Price"},
                       color_discrete_sequence=[PALETTE["taupe"]])
    fig.update_yaxes(title="Products")
    return _style(fig, "Price distribution")


def rating_distribution(df: pd.DataFrame) -> go.Figure | None:
    if "rating" not in df.columns:
        return None
    counts = df["rating"].round().value_counts().sort_index().reset_index()
    counts.columns = ["rating", "count"]
    fig = px.bar(counts, x="rating", y="count", labels={"rating": "Stars", "count": "Reviews"},
                 color_discrete_sequence=[PALETTE["burgundy"]])
    fig.update_xaxes(dtick=1)
    return _style(fig, "Customer rating distribution")


def rating_by_class(df: pd.DataFrame) -> go.Figure | None:
    if not {"class_name", "rating"} <= set(df.columns):
        return None
    g = df.groupby("class_name")["rating"].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 5].sort_values("mean")
    fig = px.bar(g, x="mean", y="class_name", orientation="h", hover_data=["count"],
                 labels={"mean": "Average rating", "class_name": ""},
                 color_discrete_sequence=[PALETTE["charcoal"]])
    fig.update_xaxes(range=[1, 5])
    return _style(fig, "Average rating by product class (min. 5 reviews)")


def sentiment_pie(results: pd.DataFrame) -> go.Figure | None:
    if results.empty or "sentiment" not in results:
        return None
    counts = results["sentiment"].value_counts().reset_index()
    counts.columns = ["sentiment", "count"]
    cmap = {"Positive": PALETTE["charcoal"], "Neutral": PALETTE["taupe"], "Negative": PALETTE["burgundy"]}
    fig = px.pie(counts, names="sentiment", values="count", hole=0.55, color="sentiment", color_discrete_map=cmap)
    return _style(fig, f"LLM sentiment (sample of {len(results)} reviews)")


def theme_bar(results: pd.DataFrame) -> go.Figure | None:
    if results.empty or "themes" not in results:
        return None
    t = results[["sentiment", "themes"]].explode("themes").dropna()
    if t.empty:
        return None
    counts = t.groupby(["themes", "sentiment"]).size().reset_index(name="mentions")
    cmap = {"Positive": PALETTE["charcoal"], "Neutral": PALETTE["taupe"], "Negative": PALETTE["burgundy"]}
    fig = px.bar(counts, x="mentions", y="themes", color="sentiment", orientation="h",
                 labels={"themes": ""}, color_discrete_map=cmap)
    return _style(fig, "Review themes by sentiment")


def evaluation_bars(summary: pd.DataFrame, metric: str, title: str) -> go.Figure | None:
    if summary.empty or metric not in summary or summary[metric].isna().all():
        return None
    fig = px.bar(summary, x="technique", y=metric, text=metric,
                 labels={"technique": "", metric: metric.replace("_", " ").title()},
                 color_discrete_sequence=[PALETTE["burgundy"]])
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
    return _style(fig, title, 340)


def criteria_grouped(summary: pd.DataFrame, criteria: list[str]) -> go.Figure | None:
    cols = [c for c in criteria if c in summary and summary[c].notna().any()]
    if summary.empty or not cols:
        return None
    long = summary.melt(id_vars="technique", value_vars=cols, var_name="criterion", value_name="score")
    long["criterion"] = long["criterion"].str.replace("_", " ").str.title()
    fig = px.bar(long, x="criterion", y="score", color="technique", barmode="group",
                 labels={"criterion": "", "score": "Average score (1-5)"}, color_discrete_sequence=CHART_SEQUENCE)
    fig.update_yaxes(range=[0, 5.5])
    return _style(fig, "Rubric scores by criterion", 420)
