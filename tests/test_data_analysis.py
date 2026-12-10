"""Tests for data loading, cleaning and statistics (no API key needed)."""
import io

import pandas as pd
import pytest

import config
import data_analysis as da
import data_loader as dl


@pytest.fixture
def sales():
    csv = (
        "Date,Category,Colour,Units Sold,Price,Season\n"
        "2024-01-01,dresses,Black,10,50,Autumn/Winter\n"
        "2024-01-01,dresses,Black,10,50,Autumn/Winter\n"  # duplicate
        "2024-06-01,Jeans,Blue,20,40,Spring/Summer\n"
        "2025-01-01,Dresses,Black,15,50,Autumn/Winter\n"
        "2025-06-01,Jeans,Blue,10,40,Spring/Summer\n"
        "2025-07-01,Jeans,Blue,-5,40,Spring/Summer\n"  # invalid
    )
    df, report = dl.load_dataset(io.BytesIO(csv.encode()))
    return df, report


def test_cleaning_standardises_and_dedupes(sales):
    df, report = sales
    assert {"date", "category", "color", "units_sold", "revenue"} <= set(df.columns)
    assert report.duplicates_removed == 1
    assert report.dataset_type == "sales"
    assert set(df["category"].dropna()) == {"Dresses", "Jeans"}  # case standardised
    assert df["units_sold"].isna().sum() == 1  # negative value -> missing
    assert any("revenue" in w for w in report.warnings)  # derived from price x units


def test_group_performance_shares_sum_to_100(sales):
    df, _ = sales
    perf = da.group_performance(df, "category")
    assert perf["share_pct"].sum() == pytest.approx(100, abs=0.2)
    assert perf.iloc[0]["category"] == "Dresses"  # 500 + 750 = 1,250 vs Jeans 1,200
    jeans = perf.set_index("category").loc["Jeans", "revenue"]
    assert jeans == pytest.approx(20 * 40 + 10 * 40)


def test_period_growth(sales):
    df, _ = sales
    g = da.period_growth(df, "category").set_index("category")
    assert g.loc["Dresses", "growth_pct"] == pytest.approx(50.0)  # 500 -> 750 (duplicate removed)
    assert g.loc["Jeans", "growth_pct"] == pytest.approx(-50.0)  # 800 -> 400


def test_no_dates_means_no_growth():
    df = pd.DataFrame({"category": ["A", "B"], "units_sold": [1, 2]})
    assert da.period_growth(df, "category").empty
    assert da.monthly_trend(df).empty


def test_empty_file_raises():
    with pytest.raises(ValueError):
        dl.read_csv(io.BytesIO(b""))


def test_sample_data_loads_and_is_flagged_synthetic():
    df, report = dl.load_dataset(config.SAMPLE_SALES_FILE)
    assert report.dataset_type == "sales" and len(df) == 1440
    assert dl.is_synthetic(df)
    reviews, r = dl.load_dataset(config.SAMPLE_REVIEWS_FILE)
    assert r.dataset_type == "reviews"
    summary = da.review_summary(reviews)
    assert sum(summary["rating_distribution"].values()) == summary["reviews"]


def test_context_contains_verified_numbers():
    df, _ = dl.load_dataset(config.SAMPLE_SALES_FILE)
    ctx = da.build_data_context(df, None, synthetic=True)
    assert "SYNTHETIC" in ctx
    total = round(df["revenue"].sum(), 2)
    assert total in da.collect_verified_numbers(df, None)
