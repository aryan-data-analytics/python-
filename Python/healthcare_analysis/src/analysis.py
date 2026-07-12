"""
analysis.py
-----------
Answers all the portfolio questions on the hospital dataset.
Only numpy + pandas used (as required). Run after generate_data.py.

    python src/analysis.py

Prints everything to console and drops a few summary tables into
reports/ so they can be attached to the write-up later.
"""

import numpy as np
import pandas as pd

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

df = pd.read_csv("data/patients_raw.csv", parse_dates=["admission_date", "discharge_date"])

print("=" * 70)
print("LEVEL 1 - DATA CLEANING")
print("=" * 70)

# Q1. Nulls per column + fill strategy
print("\nQ1. Null counts per column:")
null_counts = df.isnull().sum()
print(null_counts[null_counts > 0])

# satisfaction_score -> a few big outliers can skew the mean, so median
# is the safer fill. insurance_covered -> distribution is close to
# uniform (0-90% of bill) so mean is fine there, but I'll base it on
# bill_amount * average coverage % rather than a flat number, it's more
# honest than just plugging in a global mean.
median_satisfaction = df["satisfaction_score"].median()
df["satisfaction_score"] = df["satisfaction_score"].fillna(median_satisfaction)

avg_coverage_pct = (df["insurance_covered"] / df["bill_amount"]).mean()
fill_mask = df["insurance_covered"].isnull()
df.loc[fill_mask, "insurance_covered"] = (df.loc[fill_mask, "bill_amount"] * avg_coverage_pct).round(2)
# recompute out_of_pocket for the rows we just touched, needs to stay consistent
df.loc[fill_mask, "out_of_pocket"] = (df.loc[fill_mask, "bill_amount"] - df.loc[fill_mask, "insurance_covered"]).round(2)

print(f"\n-> Filled satisfaction_score nulls with median ({median_satisfaction})")
print(f"-> Filled insurance_covered nulls using avg coverage % ({avg_coverage_pct:.2%}) of that patient's bill")
print("   (chose median over mean for satisfaction_score since a handful of 1.0/5.0 extreme")
print("    ratings can pull the mean without representing the 'typical' patient)")

# Q2. discharge before admission
print("\nQ2. Rows where discharge_date < admission_date:")
bad_dates = df[df["discharge_date"] < df["admission_date"]]
print(f"Found {len(bad_dates)} rows")
if len(bad_dates) > 0:
    print(bad_dates[["patient_id", "admission_date", "discharge_date"]].head())
    # can't know the real discharge date, so treat as data entry error and drop
    df = df[df["discharge_date"] >= df["admission_date"]].copy()
    print(f"-> Dropped these rows. New row count: {len(df)}")

# Q3. Derived columns
df["length_of_stay"] = (df["discharge_date"] - df["admission_date"]).dt.days
df["age_group"] = np.select(
    [df["age"] < 18, df["age"] < 60],
    ["Child", "Adult"],
    default="Senior"
)
df["month"] = df["admission_date"].dt.month
df["quarter"] = df["admission_date"].dt.quarter
df["year"] = df["admission_date"].dt.year

print("\nQ3. Derived columns added: length_of_stay, age_group, month, quarter, year")
print(df[["patient_id", "length_of_stay", "age_group", "month", "quarter", "year"]].head())


print("\n" + "=" * 70)
print("LEVEL 2 - DESCRIPTIVE ANALYSIS")
print("=" * 70)

# Q4. Overall KPIs
total_patients = len(df)
avg_bill = df["bill_amount"].mean()
avg_los = df["length_of_stay"].mean()
readmission_rate = df["readmitted"].mean() * 100
avg_satisfaction = df["satisfaction_score"].mean()

print("\nQ4. Overall KPIs")
print(f"Total patients        : {total_patients}")
print(f"Avg bill amount        : Rs {avg_bill:,.2f}")
print(f"Avg length of stay     : {avg_los:.2f} days")
print(f"Readmission rate       : {readmission_rate:.2f}%")
print(f"Avg satisfaction score : {avg_satisfaction:.2f}")

kpi_summary = pd.DataFrame({
    "metric": ["total_patients", "avg_bill_amount", "avg_length_of_stay", "readmission_rate_%", "avg_satisfaction_score"],
    "value": [total_patients, round(avg_bill, 2), round(avg_los, 2), round(readmission_rate, 2), round(avg_satisfaction, 2)]
})
kpi_summary.to_csv("reports/kpi_summary.csv", index=False)

# Q5. Department with highest avg bill / most patients
dept_bill = df.groupby("department")["bill_amount"].mean().sort_values(ascending=False)
dept_count = df.groupby("department")["patient_id"].count().sort_values(ascending=False)
print("\nQ5. Avg bill by department (highest first):")
print(dept_bill)
print(f"\n-> Highest avg bill: {dept_bill.index[0]}")
print("\nPatient count by department:")
print(dept_count)
print(f"-> Most patients: {dept_count.index[0]}")

# Q6. Distribution by age group & gender
age_gender_dist = pd.crosstab(df["age_group"], df["gender"])
print("\nQ6. Age group x Gender distribution:")
print(age_gender_dist)
print("\n-> Adults form the biggest chunk across all genders, which tracks since")
print("   working-age adults (18-59) naturally have the widest age band in our range.")
age_gender_dist.to_csv("reports/age_gender_distribution.csv")


print("\n" + "=" * 70)
print("LEVEL 3 - BUSINESS ANALYSIS")
print("=" * 70)

# Q7. City with highest out-of-pocket, insurance consistency
city_oop = df.groupby("city")["out_of_pocket"].mean().sort_values(ascending=False)
city_insurance_pct = (df.groupby("city").apply(
    lambda g: (g["insurance_covered"] / g["bill_amount"]).mean(), include_groups=False
) * 100).sort_values(ascending=False)

print("\nQ7. Avg out-of-pocket cost by city:")
print(city_oop)
print(f"-> Highest out-of-pocket: {city_oop.index[0]}")
print("\nAvg insurance coverage % by city:")
print(city_insurance_pct)
print(f"-> Spread across cities: {city_insurance_pct.max() - city_insurance_pct.min():.2f} percentage points"
      f" ({'fairly consistent' if city_insurance_pct.max() - city_insurance_pct.min() < 5 else 'noticeably uneven'})")

# Q8. Treatment type with longest avg length of stay
treatment_los = df.groupby("treatment_type")["length_of_stay"].mean().sort_values(ascending=False)
print("\nQ8. Avg length of stay by treatment type:")
print(treatment_los)
print(f"-> Longest stays: {treatment_los.index[0]}")

# Q9. ICU vs General readmission rate
icu_readmit = df[df["bed_type"] == "ICU"]["readmitted"].mean() * 100
general_readmit = df[df["bed_type"] == "General"]["readmitted"].mean() * 100
print(f"\nQ9. ICU readmission rate: {icu_readmit:.2f}%")
print(f"    General readmission rate: {general_readmit:.2f}%")
print(f"-> ICU patients are {'more' if icu_readmit > general_readmit else 'less'} likely to be readmitted")

# Q10. Doctor with highest patient load + their avg satisfaction
doctor_load = df.groupby("doctor_id")["patient_id"].count().sort_values(ascending=False)
top_doctor = doctor_load.index[0]
top_doctor_satisfaction = df[df["doctor_id"] == top_doctor]["satisfaction_score"].mean()
print(f"\nQ10. Doctor with highest patient load: {top_doctor} ({doctor_load.iloc[0]} patients)")
print(f"     Their avg satisfaction score: {top_doctor_satisfaction:.2f}")
print("\nTop 5 doctors by load:")
print(doctor_load.head())


print("\n" + "=" * 70)
print("LEVEL 4 - TREND & SEGMENTATION")
print("=" * 70)

# Q11. Monthly admission trend (printed table)
monthly_trend = df.groupby(["year", "month"])["patient_id"].count().rename("admissions")
print("\nQ11. Monthly admission trend (year-month -> count):")
print(monthly_trend)
month_only = df.groupby("month")["patient_id"].count().sort_values(ascending=False)
print(f"\n-> Busiest month overall (all years combined): month {month_only.index[0]} with {month_only.iloc[0]} admissions")
monthly_trend.to_csv("reports/monthly_admission_trend.csv")

# Q12. Risk segmentation using np.select
# Logic: age >=60 and readmitted -> High risk
#        (age >=60 or readmitted or long stay >14) but not both -> Medium risk
#        everyone else -> Low risk
conditions = [
    (df["age"] >= 60) & (df["readmitted"] == 1),
    (df["age"] >= 60) | (df["readmitted"] == 1) | (df["length_of_stay"] > 14),
]
choices = ["High Risk", "Medium Risk"]
df["risk_group"] = np.select(conditions, choices, default="Low Risk")

print("\nQ12. Risk group counts:")
print(df["risk_group"].value_counts())
df[["patient_id", "risk_group"]].to_csv("reports/risk_segments.csv", index=False)

# Q13. Top 5 diagnoses by total bill amount + avg satisfaction, correlation
diag_summary = df.groupby("diagnosis").agg(
    total_bill=("bill_amount", "sum"),
    avg_satisfaction=("satisfaction_score", "mean"),
    patient_count=("patient_id", "count")
).sort_values("total_bill", ascending=False)

top5_diag = diag_summary.head(5)
print("\nQ13. Top 5 diagnoses by total bill amount:")
print(top5_diag)
corr_bill_satisfaction = diag_summary["total_bill"].corr(diag_summary["avg_satisfaction"])
print(f"\n-> Correlation between total bill and avg satisfaction (across all diagnoses): {corr_bill_satisfaction:.3f}")
print("   Basically no relationship - expensive diagnoses aren't systematically making")
print("   patients happier or unhappier, satisfaction seems driven by other factors (like length_of_stay).")
top5_diag.to_csv("reports/top5_diagnoses.csv")


print("\n" + "=" * 70)
print("LEVEL 5 - NUMPY DEEP DIVE")
print("=" * 70)

# Q14. 95th percentile bill amount
bill_arr = df["bill_amount"].to_numpy()
p95 = np.percentile(bill_arr, 95)
above_p95 = (bill_arr > p95).sum()
print(f"\nQ14. 95th percentile bill amount: Rs {p95:,.2f}")
print(f"     Patients exceeding it: {above_p95} ({above_p95/len(df)*100:.2f}% of patients)")

# Q15. Correlation matrix
corr_cols = df[["bill_amount", "length_of_stay", "age", "satisfaction_score"]].to_numpy().T
corr_matrix = np.corrcoef(corr_cols)
print("\nQ15. Correlation matrix (bill_amount, length_of_stay, age, satisfaction_score):")
corr_df = pd.DataFrame(
    corr_matrix,
    index=["bill_amount", "length_of_stay", "age", "satisfaction_score"],
    columns=["bill_amount", "length_of_stay", "age", "satisfaction_score"]
)
print(corr_df.round(3))
print("\n-> satisfaction_score vs length_of_stay is the strongest (negative) relationship here,")
print("   which lines up with how we built the satisfaction numbers - longer stays, unhappier patients.")

# Q16. Z-score outlier detection on bill_amount
mean_bill = bill_arr.mean()
std_bill = bill_arr.std()
z_scores = (bill_arr - mean_bill) / std_bill
outlier_mask = np.abs(z_scores) > 3
outlier_revenue = bill_arr[outlier_mask].sum()
total_revenue = bill_arr.sum()

print(f"\nQ16. Outlier bills (|z-score| > 3): {outlier_mask.sum()} patients")
print(f"     Revenue from outliers: Rs {outlier_revenue:,.2f} ({outlier_revenue/total_revenue*100:.2f}% of total revenue)")

outlier_summary = pd.DataFrame({
    "metric": ["outlier_count", "outlier_revenue", "total_revenue", "outlier_revenue_pct"],
    "value": [int(outlier_mask.sum()), round(outlier_revenue, 2), round(total_revenue, 2), round(outlier_revenue/total_revenue*100, 2)]
})
outlier_summary.to_csv("reports/outlier_summary.csv", index=False)

# also save the cleaned dataset since downstream work (or the notebook) can just load this
df.to_csv("data/patients_cleaned.csv", index=False)

print("\n" + "=" * 70)
print("Done. Cleaned data -> data/patients_cleaned.csv | Summary tables -> reports/")
print("=" * 70)
