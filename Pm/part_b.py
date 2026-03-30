# ============================================================
# Week 05 · Day 25 — PM Session
# Part B: Stretch Problem (30%)
# Create one Regression + one Classification example with
# Input, Output, and Use Case explained
# ============================================================

import pandas as pd
import numpy as np

print("=" * 65)
print(" PART B — STRETCH PROBLEM")
print("=" * 65)

# ──────────────────────────────────────────────────────────
# REGRESSION EXAMPLE — House Price Prediction
# ──────────────────────────────────────────────────────────
print("""
════════════════════════════════════════════════════════════════
 REGRESSION EXAMPLE: House Price Prediction
════════════════════════════════════════════════════════════════

USE CASE:
  A real estate platform wants to automatically estimate the
  fair market value of any house listed for sale. Sellers can
  get an instant price estimate; buyers can judge if a listing
  is overpriced or underpriced.

INPUT (Features X):
  • Area_sqft      — size of the house in square feet
  • Bedrooms       — number of bedrooms
  • Bathrooms      — number of bathrooms
  • LocationScore  — neighbourhood rating (1-10)
  • AgeYears       — how old the house is

OUTPUT (Target y):
  • Price_Lakhs    — predicted price in Indian Rupees (Lakhs)
  • This is a CONTINUOUS value (e.g., ₹52.5L, ₹89.3L)
  • Can be any real number — not a fixed set of categories

WHY REGRESSION?
  The output (house price) is a continuous numeric value.
  There is a meaningful numerical relationship between features
  and the target (more area = higher price, etc.)
""")

# Build the regression dataset
reg_data = {
    'Area_sqft':    [600,  800,  1000, 1200, 1400, 1600, 1800, 2000, 2200, 2500],
    'Bedrooms':     [1,    2,    2,    3,    3,    3,    4,    4,    4,    5],
    'Bathrooms':    [1,    1,    2,    2,    2,    3,    3,    3,    4,    4],
    'LocationScore':[5,    6,    6,    7,    7,    8,    8,    9,    9,    10],
    'AgeYears':     [15,   10,   8,    5,    12,   3,    7,    2,    4,    1],
    'Price_Lakhs':  [22,   32,   42,   55,   50,   72,   80,   95,   102,  130]
}

reg_df = pd.DataFrame(reg_data)

print("Regression Dataset:")
print(reg_df.to_string(index=False))

X_reg = reg_df.drop(columns=['Price_Lakhs'])
y_reg = reg_df['Price_Lakhs']

print(f"\nFeatures (X) shape : {X_reg.shape}")
print(f"Target  (y) range  : ₹{y_reg.min()}L  to  ₹{y_reg.max()}L")
print(f"Target  (y) mean   : ₹{y_reg.mean():.1f}L")
print(f"Target type        : Continuous float/int → REGRESSION ✅")

print("""
Pattern observed:
  • Larger area    → Higher price (positive correlation)
  • Higher location score → Higher price
  • Newer house    → Slightly higher price
  → These patterns are what a Regression model learns to capture.
""")

# ──────────────────────────────────────────────────────────
# CLASSIFICATION EXAMPLE — Heart Disease Risk Prediction
# ──────────────────────────────────────────────────────────
print("""
════════════════════════════════════════════════════════════════
 CLASSIFICATION EXAMPLE: Heart Disease Risk Prediction
════════════════════════════════════════════════════════════════

USE CASE:
  A hospital's clinical decision support system automatically
  screens incoming patients and flags those at HIGH RISK for
  heart disease. Doctors can prioritise these patients for
  immediate diagnostic tests and preventive treatment.

INPUT (Features X):
  • Age              — patient's age in years
  • Cholesterol      — cholesterol level (mg/dL)
  • BloodPressure    — systolic blood pressure (mmHg)
  • Smoker           — 1 if the patient smokes, 0 otherwise
  • DiabetesHistory  — 1 if family diabetes history, 0 otherwise

OUTPUT (Target y):
  • HeartDisease     — 0 = Low Risk | 1 = High Risk
  • This is a DISCRETE CATEGORY — not a continuous number
  • There are only 2 possible outputs (binary classification)

WHY CLASSIFICATION?
  The output is a category (High Risk / Low Risk), not a number.
  We don't need to know HOW MUCH risk — just WHICH class they fall in.
""")

# Build the classification dataset
clf_data = {
    'Age':             [28, 35, 42, 50, 55, 60, 33, 48, 52, 65, 38, 70],
    'Cholesterol':     [170, 180, 220, 260, 290, 310, 175, 240, 270, 320, 190, 335],
    'BloodPressure':   [110, 118, 125, 138, 145, 158, 112, 135, 142, 162, 120, 170],
    'Smoker':          [0,   0,   1,   1,   1,   1,   0,   0,   1,   1,   0,   1],
    'DiabetesHistory': [0,   0,   0,   1,   1,   1,   0,   1,   0,   1,   0,   1],
    'HeartDisease':    [0,   0,   0,   1,   1,   1,   0,   1,   1,   1,   0,   1]
}

clf_df = pd.DataFrame(clf_data)

print("Classification Dataset:")
print(clf_df.to_string(index=False))

X_clf = clf_df.drop(columns=['HeartDisease'])
y_clf = clf_df['HeartDisease']

print(f"\nFeatures (X) shape     : {X_clf.shape}")
print(f"Target  (y) categories : {sorted(y_clf.unique())}  →  0=Low Risk, 1=High Risk")
print(f"Class distribution:")
print(y_clf.value_counts().rename({0: 'Low Risk', 1: 'High Risk'}).to_string())
print(f"\nTarget type            : Discrete categories → CLASSIFICATION ✅")

print("""
Pattern observed:
  • Higher age + higher cholesterol + smoker → more likely High Risk
  • Young, non-smoker, low cholesterol → Low Risk
  → These patterns are what a Classification model learns to separate.

COMPARISON SUMMARY:
  ┌──────────────────┬────────────────────────┬────────────────────────┐
  │ Feature          │ Regression Example      │ Classification Example │
  ├──────────────────┼────────────────────────┼────────────────────────┤
  │ Problem          │ House Price Prediction  │ Heart Disease Risk     │
  │ Input            │ Area, Rooms, Location   │ Age, BP, Cholesterol   │
  │ Output           │ ₹52.5 Lakhs (number)    │ High Risk (category)   │
  │ Output Type      │ Continuous              │ Discrete               │
  │ Algorithm        │ Linear / XGBoost Reg    │ Logistic Reg / SVM     │
  │ Evaluation Metric│ RMSE, MAE, R²           │ Accuracy, F1, AUC-ROC  │
  │ Use Case         │ Real estate pricing     │ Clinical triage        │
  └──────────────────┴────────────────────────┴────────────────────────┘
""")
