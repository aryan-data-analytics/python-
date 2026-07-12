"""
generate_data.py
-----------------
Builds a synthetic retail transactions dataset used as the input for the
analysis pipeline. Only NumPy + Pandas are used so the project stays
dependency-light and easy to run on any machine.
"""

import numpy as np
import pandas as pd


def make_retail_dataset(random_seed: int = 7, num_records: int = 5000) -> pd.DataFrame:
    """Return a DataFrame of fake-but-realistic retail order records."""
    rng = np.random.default_rng(random_seed)

    region_list = ["North", "South", "East", "West", "Central"]
    category_list = ["Electronics", "Clothing", "Groceries", "Furniture", "Stationery"]
    sub_category_lookup = {
        "Electronics": ["Mobiles", "Laptops", "Accessories"],
        "Clothing": ["Men", "Women", "Kids"],
        "Groceries": ["Dairy", "Bakery", "Beverages"],
        "Furniture": ["Office", "Home", "Outdoor"],
        "Stationery": ["Pens", "Notebooks", "Art Supplies"],
    }
    channel_list = ["Online", "In-Store", "Wholesale"]
    payment_list = ["Credit Card", "Debit Card", "Cash", "UPI"]

    # spread orders across 3 calendar years, then shuffle into a random order
    order_dates = pd.date_range("2022-01-01", "2024-12-31", periods=num_records)
    order_dates = rng.permutation(order_dates)
    order_dates = pd.Series(order_dates).sort_values().to_numpy()

    category_col = rng.choice(category_list, size=num_records, p=[0.25, 0.20, 0.30, 0.15, 0.10])
    sub_category_col = np.array([rng.choice(sub_category_lookup[cat]) for cat in category_col])
    region_col = rng.choice(region_list, size=num_records)
    channel_col = rng.choice(channel_list, size=num_records, p=[0.45, 0.40, 0.15])
    payment_col = rng.choice(payment_list, size=num_records)

    # rough starting price point per category, then add random variation per order
    base_price_by_category = {
        "Electronics": 15000, "Clothing": 1200, "Groceries": 200,
        "Furniture": 8000, "Stationery": 150,
    }
    starting_price = np.array([base_price_by_category[c] for c in category_col], dtype=float)
    price_multiplier = rng.uniform(0.7, 1.5, size=num_records)
    unit_price_col = np.round(starting_price * price_multiplier, 2)

    qty_col = rng.integers(1, 15, size=num_records)
    discount_choices = [0, 5, 10, 15, 20]
    discount_col = rng.choice(discount_choices, size=num_records, p=[0.40, 0.25, 0.20, 0.10, 0.05]).astype(float)

    gross_revenue = unit_price_col * qty_col * (1 - discount_col / 100)
    revenue_col = np.round(gross_revenue, 2)

    cost_share = rng.uniform(0.45, 0.75, size=num_records)
    cogs_col = np.round(revenue_col * cost_share, 2)
    profit_col = np.round(revenue_col - cogs_col, 2)

    # simulate real-world messiness: a handful of missing discounts / payment types
    missing_discount_rows = rng.choice(num_records, size=int(num_records * 0.03), replace=False)
    missing_payment_rows = rng.choice(num_records, size=int(num_records * 0.02), replace=False)
    discount_col[missing_discount_rows] = np.nan

    payment_col = payment_col.astype(object)
    payment_col[missing_payment_rows] = None

    customer_id_col = [f"CUST{rng.integers(1000, 9999)}" for _ in range(num_records)]
    order_id_col = [f"ORD{10000 + i}" for i in range(num_records)]

    sales_df = pd.DataFrame({
        "order_id": order_id_col,
        "date": order_dates,
        "customer_id": customer_id_col,
        "region": region_col,
        "category": category_col,
        "sub_category": sub_category_col,
        "channel": channel_col,
        "payment_method": payment_col,
        "unit_price": unit_price_col,
        "quantity": qty_col,
        "discount_pct": discount_col,
        "revenue": revenue_col,
        "cogs": cogs_col,
        "profit": profit_col,
    })

    return sales_df


if __name__ == "__main__":
    sales_df = make_retail_dataset()
    sales_df.to_csv("data/retail_sales_raw.csv", index=False)
    print(f"Saved synthetic dataset -> data/retail_sales_raw.csv | shape: {sales_df.shape}")
