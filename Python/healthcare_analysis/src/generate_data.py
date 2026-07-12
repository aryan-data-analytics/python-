"""
generate_data.py
-----------------
Creates a fake but realistic hospital patient dataset so we have something
to clean and analyse. Numbers/ranges are made up but kept sensible for an
Indian multi-city hospital network.

Run this once from the project root:
    python src/generate_data.py
It writes data/patients_raw.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 5000

# ---------------------------------------------------------------
# 1. Patient IDs
# ---------------------------------------------------------------
patient_id = ["PAT" + str(i) for i in range(1001, 1001 + n)]

# ---------------------------------------------------------------
# 2. Admission dates (spread across 2022-2024)
# ---------------------------------------------------------------
date_pool = pd.date_range("2022-01-01", "2024-12-31", freq="D")
admission_date = pd.Series(np.random.choice(date_pool, size=n))

# ---------------------------------------------------------------
# 3. Discharge dates = admission + random stay length (1-30 days)
# ---------------------------------------------------------------
stay_length = np.random.randint(1, 31, size=n)
discharge_date = admission_date + pd.to_timedelta(stay_length, unit="D")

# ---------------------------------------------------------------
# 4. Demographics / categorical fields
# ---------------------------------------------------------------
age = np.random.randint(1, 91, size=n)

gender = np.random.choice(["Male", "Female", "Other"], size=n, p=[0.49, 0.48, 0.03])

city = np.random.choice(
    ["Delhi", "Mumbai", "Chennai", "Kolkata"],
    size=n,
    p=[0.3, 0.3, 0.22, 0.18]
)

department = np.random.choice(
    ["Cardiology", "Ortho", "Neurology", "Pediatrics", "General"],
    size=n,
    p=[0.22, 0.2, 0.15, 0.18, 0.25]
)

doctor_id = np.random.choice(
    ["DOC" + str(i).zfill(3) for i in range(1, 21)],
    size=n
)

diagnosis_list = [
    "Hypertension", "Diabetes", "Fracture", "Pneumonia", "Migraine",
    "Asthma", "Appendicitis", "Arthritis", "Cardiac Arrhythmia",
    "Gastroenteritis", "Kidney Stones", "Dengue", "Typhoid",
    "Epilepsy", "Bronchitis"
]
diagnosis = np.random.choice(diagnosis_list, size=n)

treatment_type = np.random.choice(
    ["Surgery", "Medication", "Therapy", "Observation"],
    size=n,
    p=[0.2, 0.45, 0.15, 0.2]
)

bed_type = np.random.choice(
    ["General", "Semi-Private", "Private", "ICU"],
    size=n,
    p=[0.45, 0.25, 0.2, 0.1]
)

# ---------------------------------------------------------------
# 5. Bill amount - different base ranges per department, then
#    nudged further by bed_type and treatment_type so the numbers
#    aren't purely random.
# ---------------------------------------------------------------
dept_base = {
    "Cardiology": (40000, 250000),
    "Ortho": (30000, 180000),
    "Neurology": (35000, 220000),
    "Pediatrics": (10000, 90000),
    "General": (8000, 70000),
}

bill_amount = np.zeros(n)
for dept, (low, high) in dept_base.items():
    mask = department == dept
    bill_amount[mask] = np.random.uniform(low, high, size=mask.sum())

bed_multiplier = np.select(
    [bed_type == "ICU", bed_type == "Private", bed_type == "Semi-Private"],
    [1.6, 1.3, 1.1],
    default=1.0
)
treatment_multiplier = np.select(
    [treatment_type == "Surgery", treatment_type == "Therapy"],
    [1.4, 1.1],
    default=1.0
)
bill_amount = np.round(bill_amount * bed_multiplier * treatment_multiplier, 2)

# ---------------------------------------------------------------
# 6. Insurance coverage (0-90% of bill) + out of pocket
# ---------------------------------------------------------------
insurance_pct = np.random.uniform(0, 0.9, size=n)
insurance_covered = np.round(bill_amount * insurance_pct, 2)
out_of_pocket = np.round(bill_amount - insurance_covered, 2)

# ---------------------------------------------------------------
# 7. Readmitted flag - ICU / Surgery patients slightly more likely
# ---------------------------------------------------------------
readmit_prob = np.select(
    [bed_type == "ICU", treatment_type == "Surgery"],
    [0.25, 0.18],
    default=0.08
)
readmitted = (np.random.uniform(0, 1, size=n) < readmit_prob).astype(int)

# ---------------------------------------------------------------
# 8. Satisfaction score (1-5), roughly inverse to length of stay
# ---------------------------------------------------------------
satisfaction_score = np.clip(
    np.round(np.random.normal(4.0 - stay_length / 60, 0.6, size=n), 1),
    1.0, 5.0
)

# ---------------------------------------------------------------
# Assemble dataframe
# ---------------------------------------------------------------
df = pd.DataFrame({
    "patient_id": patient_id,
    "admission_date": admission_date,
    "discharge_date": discharge_date,
    "age": age,
    "gender": gender,
    "city": city,
    "department": department,
    "doctor_id": doctor_id,
    "diagnosis": diagnosis,
    "treatment_type": treatment_type,
    "bill_amount": bill_amount,
    "insurance_covered": insurance_covered,
    "out_of_pocket": out_of_pocket,
    "readmitted": readmitted,
    "satisfaction_score": satisfaction_score,
    "bed_type": bed_type,
})

# ---------------------------------------------------------------
# 9. Inject nulls to make the cleaning step meaningful
#    ~4% in satisfaction_score, ~2% in insurance_covered
#    (out_of_pocket left as-is on purpose, will need recompute later)
# ---------------------------------------------------------------
null_idx_satisfaction = np.random.choice(n, size=int(0.04 * n), replace=False)
df.loc[null_idx_satisfaction, "satisfaction_score"] = np.nan

null_idx_insurance = np.random.choice(n, size=int(0.02 * n), replace=False)
df.loc[null_idx_insurance, "insurance_covered"] = np.nan

# also sneak in a handful of bad rows where discharge < admission
# (data entry mistakes happen) - good for the cleaning exercise
bad_rows = np.random.choice(n, size=15, replace=False)
df.loc[bad_rows, "discharge_date"] = df.loc[bad_rows, "admission_date"] - pd.to_timedelta(
    np.random.randint(1, 5, size=15), unit="D"
)

# ---------------------------------------------------------------
# Save
# ---------------------------------------------------------------
df.to_csv("data/patients_raw.csv", index=False)
print(f"Saved {len(df)} rows -> data/patients_raw.csv")
print(df.head())
