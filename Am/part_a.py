# ============================================================
# Week 05 · Day 25 — AM Session
# Part A: Concept Application (40%)
# Topics: EDA · Basic Exploration · Data Cleaning · Statistics
# ============================================================

import pandas as pd
import numpy as np

# ── Load Dataset ──────────────────────────────────────────
# Using Titanic dataset (891 rows, 12 columns)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("=" * 60)
print(" PART A — CONCEPT APPLICATION")
print("=" * 60)

# ──────────────────────────────────────────────────────────
# 1. BASIC EXPLORATION
# ──────────────────────────────────────────────────────────
print("\n--- Display First 5 Rows ---")
print(df.head())

print("\n--- Display Last 5 Rows ---")
print(df.tail())

print("\n--- Shape (rows, columns) ---")
print(f"Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")

print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- Data Types ---")
print(df.dtypes)

# ──────────────────────────────────────────────────────────
# 2. DATA CLEANING
# ──────────────────────────────────────────────────────────
print("\n\n--- Identify Missing Values ---")
print(df.isnull().sum())

print("\n--- Missing Values in % ---")
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
print(missing_pct[missing_pct > 0])

# Fill Age with median (robust to outliers)
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill Embarked with mode (most frequent port)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin — too many missing values (>77%)
df.drop(columns=['Cabin'], inplace=True)

print("\n--- Missing Values AFTER Cleaning ---")
print(df.isnull().sum())
print("\n✅ Age filled with median | Embarked filled with mode | Cabin dropped")

# ──────────────────────────────────────────────────────────
# 3. DESCRIPTIVE STATISTICS
# ──────────────────────────────────────────────────────────
print("\n\n--- describe() Output ---")
print(df.describe())

print("\n--- Interpretation ---")
print(f"  Mean Age    : {df['Age'].mean():.2f}  → average passenger was ~{df['Age'].mean():.0f} years old")
print(f"  Min Fare    : {df['Fare'].min():.2f}  → cheapest ticket price")
print(f"  Max Fare    : {df['Fare'].max():.2f}  → most expensive ticket (1st class luxury)")
print(f"  Std Fare    : {df['Fare'].std():.2f}  → huge spread shows major class gap")
print(f"  Survival %  : {df['Survived'].mean()*100:.1f}%  → only ~38% survived")
print(f"  Median Age  : {df['Age'].median():.1f}  → half the passengers were under {df['Age'].median():.0f}")

# ──────────────────────────────────────────────────────────
# 4. CATEGORICAL ANALYSIS
# ──────────────────────────────────────────────────────────
print("\n\n--- Unique Values in Categorical Columns ---")
for col in ['Sex', 'Embarked', 'Pclass']:
    print(f"  {col}: {df[col].unique().tolist()}")

print("\n--- Frequency Count: Sex ---")
print(df['Sex'].value_counts())

print("\n--- Frequency Count: Passenger Class (Pclass) ---")
print(df['Pclass'].value_counts())

print("\n--- Frequency Count: Port of Embarkation ---")
print(df['Embarked'].value_counts())

print("\n--- Survived Count ---")
print(df['Survived'].value_counts().rename({0: 'Did not survive', 1: 'Survived'}))
