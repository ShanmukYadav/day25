# ============================================================
# Week 05 · Day 25 — PM Session
# Part A: Concept Application (40%)
# Topics: ML Types · Regression vs Classification · DataFrames
# ============================================================

import pandas as pd
import numpy as np

print("=" * 65)
print(" PART A — CONCEPT APPLICATION")
print("=" * 65)

# ──────────────────────────────────────────────────────────
# 1. PROBLEM IDENTIFICATION
# ──────────────────────────────────────────────────────────
print("""
--- Classify as Supervised / Unsupervised / Reinforcement ---

┌────┬───────────────────────────────────────────────────────┬──────────────────────────┬────────────────────┐
│ No │ Problem Statement                                     │ Type                     │ Sub-type           │
├────┼───────────────────────────────────────────────────────┼──────────────────────────┼────────────────────┤
│  1 │ Spam detection using past labeled emails              │ Supervised Learning      │ Classification     │
│  2 │ Grouping customers by purchasing behavior (no labels) │ Unsupervised Learning    │ Clustering         │
│  3 │ Robot learns to walk via rewards for correct movement │ Reinforcement Learning   │ Policy Gradient    │
│  4 │ Predict house prices from area, location, rooms       │ Supervised Learning      │ Regression         │
│  5 │ Recommend similar products from browsing history      │ Unsupervised Learning    │ Collaborative Filt │
└────┴───────────────────────────────────────────────────────┴──────────────────────────┴────────────────────┘

Detailed Reasoning:

1. SPAM DETECTION → Supervised (Classification)
   • Historical emails are labeled as "spam" or "not spam"
   • The model LEARNS from these labeled examples
   • Output is a discrete class: spam / not spam
   • Algorithm: Naive Bayes, Logistic Regression, SVM

2. CUSTOMER GROUPING → Unsupervised (Clustering)
   • NO predefined labels — no one has told the system what groups exist
   • The algorithm discovers natural groupings on its own
   • Output: cluster IDs (e.g., cluster 0 = budget buyers, cluster 1 = premium buyers)
   • Algorithm: K-Means, DBSCAN, Hierarchical Clustering

3. ROBOT WALKING → Reinforcement Learning
   • The robot is the AGENT; the environment gives REWARDS
   • No dataset — learns through trial and error over many episodes
   • Takes ACTION → observes STATE → receives REWARD → updates policy
   • Algorithm: PPO, Q-Learning, A3C

4. HOUSE PRICE PREDICTION → Supervised (Regression)
   • Training data has known house prices (labels exist)
   • Output is a CONTINUOUS number (₹45,00,000)
   • Not a category — exact numeric value is predicted
   • Algorithm: Linear Regression, XGBoost, Random Forest

5. PRODUCT RECOMMENDATION → Unsupervised (Collaborative Filtering)
   • No explicit labels — the system finds similar users/products
   • Discovers hidden patterns in browsing/purchase behavior
   • Can also use matrix factorisation (a form of dimensionality reduction)
   • Algorithm: KNN, SVD, Neural Collaborative Filtering
""")

# ──────────────────────────────────────────────────────────
# 2. REGRESSION vs CLASSIFICATION
# ──────────────────────────────────────────────────────────
print("""
--- Regression vs Classification: Identify by Target Variable ---

Problem                              | Target Variable      | Type
─────────────────────────────────────────────────────────────────────
Predict tomorrow's temperature       | 23.5°C (number)      | Regression
Detect if a tumour is malignant      | Yes / No             | Classification
Forecast monthly electricity bill    | ₹1,240 (number)      | Regression
Classify email as spam or not        | Spam / Ham           | Classification
Predict student's final exam score   | 87.5 (number)        | Regression
Will this customer churn next month? | Yes / No             | Classification
Forecast stock price next week       | ₹3,450 (number)      | Regression
Is this transaction fraudulent?      | Fraud / Legit        | Classification

KEY RULE:
  Continuous numeric output  →  REGRESSION
  Discrete category output   →  CLASSIFICATION

JUSTIFICATION:
  Regression models output a value on a continuous scale.
  There is meaningful distance between values (e.g., ₹1000 vs ₹5000).

  Classification models output one of a fixed set of categories.
  There is no meaningful "distance" between "spam" and "not spam".
""")

# ──────────────────────────────────────────────────────────
# 3. DATASET UNDERSTANDING — Create DataFrame + Split X / y
# ──────────────────────────────────────────────────────────
print("--- Create a Pandas DataFrame for Supervised ML ---\n")

# Scenario: Predicting whether a student passes based on study habits
data = {
    'HoursStudied':  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'AttendancePct': [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    'Assignments':   [2, 3, 4, 5, 6, 6, 7, 8, 9, 10],   # out of 10
    'PrevScore':     [35, 42, 50, 55, 60, 65, 70, 75, 82, 90],
    'Passed':        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]      # TARGET: 0=Fail, 1=Pass
}

df = pd.DataFrame(data)
print("Full Dataset:")
print(df.to_string(index=True))

print("\n--- Separate Features (X) and Target (y) ---\n")

# X = all columns EXCEPT the target
X = df.drop(columns=['Passed'])

# y = only the target column
y = df['Passed']

print("Features (X) — inputs to the model:")
print(X.to_string(index=True))

print(f"\nTarget (y) — what we want to predict:")
print(y.to_frame().to_string(index=True))

print(f"\nX shape: {X.shape}  →  {X.shape[0]} samples, {X.shape[1]} features")
print(f"y shape: {y.shape}  →  {y.shape[0]} samples, 1 target")
print(f"\nTarget classes: {y.unique()}  →  0 = Failed | 1 = Passed")
print(f"Class distribution:\n{y.value_counts().rename({0: 'Failed', 1: 'Passed'})}")
