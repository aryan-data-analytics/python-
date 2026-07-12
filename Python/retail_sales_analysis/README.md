# 🛒 Retail Sales Analysis — Data & Business Analyst Portfolio Project

> **Tools:** Python · NumPy · Pandas (no other libraries)
> **Domain:** Retail / E-Commerce
> **Role Demonstrated:** Data Analyst · Business Analyst

---

## 📌 Business Problem

A mid-sized retail company operating across **5 regions** and **3 sales channels** (Online, In-Store, Wholesale) wants to understand:

1. Which **categories and sub-categories** are most and least profitable?
2. How has **revenue trended** month-over-month and quarter-over-quarter?
3. Which **customer segments** deserve retention efforts vs. re-engagement campaigns?
4. Does **offering discounts** actually improve or hurt profit margins?
5. What is the **channel-wise performance** and where should the company invest?

---

## 📁 Project Structure

```
retail_sales_analysis/

 data/
 retail_sales_raw.csv          ← Auto-generated synthetic dataset

 src/
    generate_data.py              ← Synthetic data generator (NumPy)
    analysis.py                   ← Full analysis pipeline

 reports/
 cleaned_sales_data.csv        ← Cleaned dataset (output)
 monthly_trend.csv             ← MoM revenue & growth (output)
 rfm_segments.csv              ← RFM customer segments (output)

 notebooks/
    retail_analysis_walkthrough.ipynb  ← Jupyter notebook (step-by-step)
 requirements.txt
 README.md
```

---

## 🔍 Analysis Modules

Module | Techniques Used |

1  Data Cleaning | Null imputation (median/mode), dtype enforcement, duplicate check |
2  Descriptive Stats | Mean, std, skewness, kurtosis, KPI computation |
3  Revenue & Profit | GroupBy aggregation, revenue share %, margin calculation |
4  Time-Series Trend | MoM growth rate, QoQ growth, 3-month rolling avg (NumPy) |
5  RFM Segmentation | Recency-Frequency-Monetary scoring,  quantile binning |
6  Channel & Discount | Channel performance, discount bucket impact on margins |
7  Top/Bottom Analysis | Sub-category ranking by revenue and margin |
8  NumPy Stats | Percentiles, Z-score outlier detection, correlation matrix, weighted avg |

---

## 💡 Key Business Insights (Sample)

- **Electronics** drives the highest revenue but also has the highest unit cost; margins are moderate.
- **Groceries** has the most orders but the smallest average order value.
- **Online channel** generates the most revenue; Wholesale has the best profit margin.
- Discounts above **15%** show a measurable drop in profit margin — pricing strategy needs review.
- **RFM segmentation** identifies Champions and Loyal Customers who respond to loyalty programs, and At-Risk customers who need win-back campaigns.
- Monthly trend shows a consistent **Q4 peak** driven by festive-season demand.

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/aryan-data-analytics/retail-sales-analysis.git
cd retail-sales-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate synthetic data
```bash
python src/generate_data.py
```

### 4. Run full analysis pipeline
```bash
python src/analysis.py
```

### 5. (Optional) Open Jupyter notebook
```bash
jupyter notebook notebooks/retail_analysis_walkthrough.ipynb
```

---

## 🧰 Tech Stack

| Library | Version | Purpose |

| Python  | 3.9+    | Core language |
| NumPy   | ≥1.23   | Statistical computations, array operations |
| Pandas  | ≥1.5    | Data manipulation, aggregation, time-series |

---

## 👩‍💼 Skills Demonstrated

- **Business Analyst**: Framing real business questions, KPI definition, actionable insights
- **Data Analyst**: Data cleaning pipeline, EDA, time-series analysis, customer segmentation (RFM)
- **Python**: Clean modular code, reusable functions, CSV I/O
- **NumPy**: Vectorised operations, percentile analysis, Z-score, correlation matrix, weighted average
- **Pandas**: GroupBy, pivot,  window functions, merge-ready outputs

---  

## 📊 Sample Output — Business KPIs

```
total_revenue             :  20,81,51,625.18
total_profit              :  8,38,08,900.59
total_orders              :  5,000
avg_order_value           :  41,630.33
overall_margin_pct        :  40.26
```

---

## 📄 License

MIT — free to use, adapt, and showcase in your portfolio.

---

*Built by [ARYAN YADAV] · Data Analyst & Business Analyst Portfolio*
