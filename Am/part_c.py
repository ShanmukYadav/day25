# ============================================================
# Week 05 · Day 25 — AM Session
# Part C: Interview Ready (20%)
# Topics: EDA Theory · Coding · describe() Interpretation
# ============================================================

import pandas as pd
import numpy as np

# ── Load & Clean Dataset ──────────────────────────────────
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)

print("=" * 60)
print(" PART C — INTERVIEW READY")
print("=" * 60)

# ──────────────────────────────────────────────────────────
# Q1 — What is EDA? Why is it important?
# ──────────────────────────────────────────────────────────
print("""
Q1 — What is EDA? Why is it important?
───────────────────────────────────────

ANSWER:
  EDA (Exploratory Data Analysis) is the process of examining and
  visualising a dataset to understand its main characteristics —
  BEFORE building any machine learning model.

  It was formally introduced by statistician John W. Tukey in 1977
  and remains the essential first step in any data science workflow.

WHAT EDA INVOLVES:
  • Understanding structure   → shape, dtypes, column names
  • Finding data quality issues → missing values, duplicates, outliers
  • Computing summary statistics → mean, median, std, min/max
  • Discovering distributions  → are values skewed? balanced?
  • Uncovering relationships   → correlations between features

WHY EDA IS IMPORTANT:
  1. Prevents "garbage in, garbage out"
       Models trained on dirty/messy data make unreliable predictions.
       EDA catches these issues first.

  2. Guides feature engineering
       EDA reveals which columns are useful, which need transformation,
       and which can be dropped.

  3. Informs model selection
       A skewed target variable suggests need for log-transformation.
       Class imbalance suggests using F1-score over accuracy.

  4. Builds intuition about the data
       Before writing a single model, you understand WHAT the data
       represents and WHAT patterns might be learnable.

  5. Communicates findings to stakeholders
       EDA outputs (charts, tables) help non-technical teams understand
       the dataset before committing to a full ML project.
""")

# ──────────────────────────────────────────────────────────
# Q2 — Coding: Filter rows where column value > average
# ──────────────────────────────────────────────────────────
print("Q2 — Write code to filter rows where a column value > average")
print("──────────────────────────────────────────────────────────────\n")

# --- General reusable pattern ---
print("# General pattern:")
print("# filtered = df[df['column_name'] > df['column_name'].mean()]\n")

# --- Applied to Age ---
avg_age = df['Age'].mean()
above_avg_age = df[df['Age'] > avg_age]

print(f"Example 1 — Passengers with Age > average age ({avg_age:.2f}):")
print(f"  Total rows in dataset   : {len(df)}")
print(f"  Rows with Age > average : {len(above_avg_age)}")
print(above_avg_age[['Name', 'Age', 'Sex', 'Pclass']].head(8).to_string(index=False))

# --- Applied to Fare ---
avg_fare = df['Fare'].mean()
above_avg_fare = df[df['Fare'] > avg_fare]

print(f"\nExample 2 — Passengers who paid Fare > average fare ({avg_fare:.2f}):")
print(f"  Rows with Fare > average : {len(above_avg_fare)}")
print(above_avg_fare[['Name', 'Fare', 'Pclass', 'Survived']].head(8).to_string(index=False))

# ──────────────────────────────────────────────────────────
# Q3 — What insights can we get from describe()?
# ──────────────────────────────────────────────────────────
print("""
Q3 — What insights can we get from describe()?
────────────────────────────────────────────────

ANSWER:
  df.describe() generates summary statistics for all numeric columns.
  Each row in its output reveals something specific about the data:

  ┌───────────┬────────────────────────────────────────────────────────┐
  │ Statistic │ What it tells you                                      │
  ├───────────┼────────────────────────────────────────────────────────┤
  │ count     │ Non-null values — spot missing data immediately        │
  │ mean      │ Average — compare with median to detect skew           │
  │ std       │ Spread/variability — high std = wide range of values   │
  │ min       │ Smallest value — check for invalid negatives or zeros  │
  │ 25% (Q1)  │ 25% of values fall below this point                   │
  │ 50% (Q2)  │ Median — robust central measure (unlike mean)         │
  │ 75% (Q3)  │ 75% of values fall below this point                   │
  │ max       │ Largest value — identify potential outliers            │
  └───────────┴────────────────────────────────────────────────────────┘

  BONUS — Derived insights:
    • IQR = Q3 - Q1           → interquartile range (outlier detection)
    • Skew check: if mean >> median → right-skewed distribution
    • if count < total rows   → missing values in that column
    • if min is negative      → might indicate data entry error
""")

print("--- describe() on our Titanic dataset ---")
print(df.describe())

print("""
Interpretation of Titanic describe():
  • Age: mean(~29) ≈ median(28) → roughly symmetric distribution
  • Fare: mean(32) >> median(14) → right-skewed (a few very expensive tickets)
  • Survived: mean=0.38 → only 38% survived (class imbalance in target)
  • SibSp/Parch: most values near 0 → most passengers travelled alone
""")
