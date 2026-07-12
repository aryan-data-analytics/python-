"""
analysis.py
-----------
End-to-end retail sales analysis pipeline built on top of the synthetic
dataset from generate_data.py. Every step prints its findings so the
script can also be read top-to-bottom like a report.

Dependencies: NumPy, Pandas.
"""

import numpy as np
import pandas as pd
from pathlib import Path



# STEP 1 - Load raw data & clean it up


def load_and_clean(csv_path: str) -> pd.DataFrame:
    """Read the raw CSV, patch missing values and add a few helper columns."""
    data = pd.read_csv(csv_path, parse_dates=["date"])

    print("=" * 60)
    print("STEP 1 - RAW DATA OVERVIEW")
    print("=" * 60)
    print(f"Rows / Cols     : {data.shape}")
    missing = data.isnull().sum()
    print(f"Missing values  :\n{missing[missing > 0]}")
    print(f"Duplicate rows  : {data.duplicated().sum()}")

    # discounts: fill blanks with the median discount for that category
    data["discount_pct"] = data.groupby("category")["discount_pct"].transform(
        lambda s: s.fillna(s.median())
    )

    # payment method: fill blanks with the most common payment type overall
    most_common_payment = data["payment_method"].mode().iloc[0]
    data["payment_method"] = data["payment_method"].fillna(most_common_payment)

    # calendar breakdown, useful for every later groupby
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["quarter"] = data["date"].dt.quarter
    data["month_name"] = data["date"].dt.strftime("%b")

    # margin per order
    data["profit_margin_pct"] = np.where(
        data["revenue"] != 0,
        np.round(data["profit"] / data["revenue"] * 100, 2),
        0.0,
    )

    # bucket each order into a rough revenue tier
    tier_conditions = [
        data["revenue"] < 500,
        (data["revenue"] >= 500) & (data["revenue"] < 5000),
        (data["revenue"] >= 5000) & (data["revenue"] < 20000),
        data["revenue"] >= 20000,
    ]
    tier_labels = ["Low (<500)", "Mid (500-5K)", "High (5K-20K)", "Premium (20K+)"]
    data["revenue_band"] = np.select(tier_conditions, tier_labels, default="Unknown")

    print(f"\nMissing values remaining: {data.isnull().sum().sum()}")
    print("Cleaning done.")
    return data



# STEP 2 - Headline KPIs


def business_kpis(data: pd.DataFrame) -> dict:
    print("\n" + "=" * 60)
    print("STEP 2 - DESCRIPTIVE STATISTICS")
    print("=" * 60)

    numeric_fields = ["unit_price", "quantity", "discount_pct",
                       "revenue", "cogs", "profit", "profit_margin_pct"]

    summary_table = data[numeric_fields].describe().T
    summary_table["skewness"] = data[numeric_fields].skew()
    summary_table["kurtosis"] = data[numeric_fields].kurt()
    print(summary_table.to_string())

    kpis = {
        "total_revenue": np.round(data["revenue"].sum(), 2),
        "total_profit": np.round(data["profit"].sum(), 2),
        "total_orders": len(data),
        "avg_order_value": np.round(data["revenue"].mean(), 2),
        "overall_margin_pct": np.round(data["profit"].sum() / data["revenue"].sum() * 100, 2),
    }

    print("\nBusiness KPIs:")
    for label, value in kpis.items():
        print(f"  {label:<25}: {value:,.2f}")

    return kpis


# STEP 3 - Revenue & profit breakdown


def category_and_region_breakdown(data: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("STEP 3 - REVENUE & PROFIT BY CATEGORY / REGION")
    print("=" * 60)

    by_category = (
        data.groupby("category")
        .agg(
            orders=("order_id", "count"),
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            avg_price=("unit_price", "mean"),
            avg_discount=("discount_pct", "mean"),
        )
        .reset_index()
    )
    by_category["margin_pct"] = np.round(by_category["profit"] / by_category["revenue"] * 100, 2)
    by_category["revenue_share_pct"] = np.round(
        by_category["revenue"] / by_category["revenue"].sum() * 100, 2
    )
    by_category = by_category.sort_values("revenue", ascending=False)

    print("\nBy category:")
    print(by_category.to_string(index=False))

    by_region = (
        data.groupby("region")
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "count"))
        .reset_index()
    )
    by_region["margin_pct"] = np.round(by_region["profit"] / by_region["revenue"] * 100, 2)
    by_region = by_region.sort_values("revenue", ascending=False)

    print("\nBy region:")
    print(by_region.to_string(index=False))

    return by_category



# STEP 4 - Trend over time


def monthly_and_quarterly_trend(data: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("STEP 4 - MONTHLY REVENUE TREND & GROWTH")
    print("=" * 60)

    monthly = (
        data.groupby(["year", "month"])
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"))
        .reset_index()
        .sort_values(["year", "month"])
    )
    monthly["mom_growth_pct"] = monthly["revenue"].pct_change().mul(100).round(2)

    # smooth the series with a simple trailing/centered 3-month average
    revenue_values = monthly["revenue"].to_numpy()
    smoothing_kernel = np.ones(3) / 3
    monthly["rolling_3m_avg"] = np.round(np.convolve(revenue_values, smoothing_kernel, mode="same"), 2)

    print(monthly.tail(12).to_string(index=False))

    quarterly = (
        data.groupby(["year", "quarter"])
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"))
        .reset_index()
    )
    quarterly["qoq_growth_pct"] = quarterly["revenue"].pct_change().mul(100).round(2)

    print("\nQuarterly revenue:")
    print(quarterly.to_string(index=False))

    return monthly



# STEP 5 - RFM customer segmentation


def rfm_segments(data: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("STEP 5 - RFM CUSTOMER SEGMENTATION")
    print("=" * 60)

    as_of_date = data["date"].max() + pd.Timedelta(days=1)

    rfm_table = (
        data.groupby("customer_id")
        .agg(
            recency=("date", lambda s: (as_of_date - s.max()).days),
            frequency=("order_id", "count"),
            monetary=("revenue", "sum"),
        )
        .reset_index()
    )

    # score each dimension 1-4 using quantile buckets
    rfm_table["r_score"] = pd.qcut(rfm_table["recency"], q=4, labels=[4, 3, 2, 1]).astype(int)
    rfm_table["f_score"] = pd.qcut(
        rfm_table["frequency"].rank(method="first"), q=4, labels=[1, 2, 3, 4]
    ).astype(int)
    rfm_table["m_score"] = pd.qcut(rfm_table["monetary"], q=4, labels=[1, 2, 3, 4]).astype(int)
    rfm_table["rfm_total"] = rfm_table["r_score"] + rfm_table["f_score"] + rfm_table["m_score"]

    def label_segment(total_score):
        if total_score >= 10:
            return "Champions"
        if total_score >= 8:
            return "Loyal Customers"
        if total_score >= 6:
            return "Potential Loyalists"
        if total_score >= 4:
            return "At Risk"
        return "Lost"

    rfm_table["segment"] = rfm_table["rfm_total"].apply(label_segment)

    segment_overview = (
        rfm_table.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
        )
        .round(2)
        .reset_index()
        .sort_values("avg_monetary", ascending=False)
    )

    print(segment_overview.to_string(index=False))
    return rfm_table



# STEP 6 - Channel performance & discount impact


def channel_and_discount_view(data: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("STEP 6 - CHANNEL PERFORMANCE & DISCOUNT IMPACT")
    print("=" * 60)

    by_channel = (
        data.groupby("channel")
        .agg(
            orders=("order_id", "count"),
            revenue=("revenue", "sum"),
            avg_revenue=("revenue", "mean"),
            avg_discount=("discount_pct", "mean"),
            profit=("profit", "sum"),
        )
        .round(2)
        .reset_index()
    )
    by_channel["margin_pct"] = np.round(by_channel["profit"] / by_channel["revenue"] * 100, 2)

    print("\nChannel breakdown:")
    print(by_channel.to_string(index=False))

    working_copy = data.copy()
    working_copy["discount_bucket"] = pd.cut(
        working_copy["discount_pct"],
        bins=[-0.1, 0, 5, 10, 15, 20],
        labels=["0%", "1-5%", "6-10%", "11-15%", "16-20%"],
    )
    discount_effect = (
        working_copy.groupby("discount_bucket", observed=True)
        .agg(
            orders=("order_id", "count"),
            avg_margin=("profit_margin_pct", "mean"),
            total_revenue=("revenue", "sum"),
        )
        .round(2)
        .reset_index()
    )

    print("\nDiscount bucket vs profit margin:")
    print(discount_effect.to_string(index=False))



# STEP 7 - Best & worst sub-categories


def best_and_worst_subcategories(data: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("STEP 7 - TOP & BOTTOM PERFORMERS")
    print("=" * 60)

    sub_category_perf = (
        data.groupby(["category", "sub_category"])
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "count"))
        .reset_index()
    )
    sub_category_perf["margin_pct"] = np.round(
        sub_category_perf["profit"] / sub_category_perf["revenue"] * 100, 2
    )

    cols_to_show = ["category", "sub_category", "revenue", "profit", "margin_pct"]

    print("\nTop 5 sub-categories by revenue:")
    print(sub_category_perf.nlargest(5, "revenue")[cols_to_show].to_string(index=False))

    print("\nBottom 5 sub-categories by margin:")
    print(sub_category_perf.nsmallest(5, "margin_pct")[cols_to_show].to_string(index=False))



# STEP 8 - Pure NumPy stats


def numpy_deep_dive(data: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("STEP 8 - NUMPY STATISTICAL ANALYSIS")
    print("=" * 60)

    revenue_arr = data["revenue"].to_numpy()

    print("\nRevenue distribution:")
    for p in (10, 25, 50, 75, 90, 95, 99):
        print(f"  P{p:<3}: Rs {np.percentile(revenue_arr, p):>12,.2f}")

    z_scores = (revenue_arr - revenue_arr.mean()) / revenue_arr.std()
    outlier_mask = np.abs(z_scores) > 3
    print(f"\nRevenue outliers (|Z| > 3): {outlier_mask.sum()} orders")
    print(f"  Outlier revenue total: Rs {data.loc[outlier_mask, 'revenue'].sum():,.2f}")

    corr_cols = ["unit_price", "quantity", "discount_pct", "revenue", "profit"]
    corr_matrix = np.corrcoef(data[corr_cols].dropna().to_numpy().T)
    print("\nCorrelation matrix (NumPy):")
    header_row = f"{'':>15}" + "".join(f"{c:>15}" for c in corr_cols)
    print(header_row)
    for row_name, row_values in zip(corr_cols, corr_matrix):
        print(f"{row_name:>15}" + "".join(f"{v:>15.3f}" for v in row_values))

    weighted_discount = np.average(
        data["discount_pct"].fillna(0).to_numpy(),
        weights=data["revenue"].to_numpy(),
    )
    print(f"\nRevenue-weighted average discount: {weighted_discount:.2f}%")



# STEP 9 - Save outputs


def save_reports(data: pd.DataFrame, rfm_table: pd.DataFrame, monthly: pd.DataFrame) -> None:
    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)

    data.to_csv(output_dir / "cleaned_sales_data.csv", index=False)
    monthly.to_csv(output_dir / "monthly_trend.csv", index=False)
    rfm_table.to_csv(output_dir / "rfm_segments.csv", index=False)

    print("\n" + "=" * 60)
    print("REPORTS SAVED -> /reports/")
    print("  - cleaned_sales_data.csv")
    print("  - monthly_trend.csv")
    print("  - rfm_segments.csv")
    print("=" * 60)



# MAIN


if __name__ == "__main__":
    RAW_DATA_PATH = "data/retail_sales_raw.csv"

    clean_data = load_and_clean(RAW_DATA_PATH)
    kpis = business_kpis(clean_data)
    category_summary = category_and_region_breakdown(clean_data)
    monthly_summary = monthly_and_quarterly_trend(clean_data)
    rfm_summary = rfm_segments(clean_data)
    channel_and_discount_view(clean_data)
    best_and_worst_subcategories(clean_data)
    numpy_deep_dive(clean_data)
    save_reports(clean_data, rfm_summary, monthly_summary)

    print("\nPipeline complete.")
