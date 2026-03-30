# ============================================================
# Week 05 · Day 25 — AM Session
# Part B: Stretch Problem (30%)
# Topics: Filtering · New Columns · Sorting · GroupBy
# ============================================================

import pandas as pd
import numpy as np

# ── Load & Clean Dataset (same as Part A) ─────────────────
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)

print("=" * 60)
print(" PART B — STRETCH PROBLEM")
print("=" * 60)

# ──────────────────────────────────────────────────────────
# 1. FILTER USING MULTIPLE CONDITIONS
# ──────────────────────────────────────────────────────────
print("\n--- Filter: Female survivors in 1st Class aged > 30 ---")
filtered = df[
    (df['Survived'] == 1) &
    (df['Sex'] == 'female') &
    (df['Pclass'] == 1) &
    (df['Age'] > 30)
]
print(filtered[['Name', 'Sex', 'Age', 'Pclass', 'Fare']].to_string(index=False))
print(f"\n  Total matches: {len(filtered)} passengers")

print("\n--- Filter: Young male passengers (Age < 10) who survived ---")
children = df[(df['Age'] < 10) & (df['Sex'] == 'male') & (df['Survived'] == 1)]
print(children[['Name', 'Age', 'Pclass', 'Survived']].to_string(index=False))

# ──────────────────────────────────────────────────────────
# 2. CREATE A NEW COLUMN BASED ON EXISTING DATA
# ──────────────────────────────────────────────────────────
print("\n\n--- New Column 1: AgeGroup (binned from Age) ---")
df['AgeGroup'] = pd.cut(
    df['Age'],
    bins=[0, 12, 18, 35, 60, 100],
    labels=['Child', 'Teen', 'YoungAdult', 'MiddleAged', 'Senior']
)
print(df['AgeGroup'].value_counts().sort_index())

print("\n--- New Column 2: FareCategory (Low / Medium / High) ---")
df['FareCategory'] = pd.cut(
    df['Fare'],
    bins=[-1, 15, 50, 600],
    labels=['Low', 'Medium', 'High']
)
print(df['FareCategory'].value_counts())

print("\n--- New Column 3: IsAlone (1 if travelling alone, else 0) ---")
df['IsAlone'] = ((df['SibSp'] == 0) & (df['Parch'] == 0)).astype(int)
print(df['IsAlone'].value_counts().rename({0: 'With Family', 1: 'Alone'}))

print("\n--- Preview of new columns ---")
print(df[['Name', 'Age', 'AgeGroup', 'Fare', 'FareCategory', 'IsAlone']].head(10).to_string(index=False))

# ──────────────────────────────────────────────────────────
# 3. SORT DATASET BY A NUMERICAL COLUMN
# ──────────────────────────────────────────────────────────
print("\n\n--- Sort by Fare (Highest to Lowest) — Top 10 ---")
sorted_df = df.sort_values('Fare', ascending=False)
print(sorted_df[['Name', 'Pclass', 'Fare', 'Survived']].head(10).to_string(index=False))

print("\n--- Sort by Age (Youngest to Oldest) — Top 10 ---")
age_sorted = df.sort_values('Age', ascending=True)
print(age_sorted[['Name', 'Age', 'Pclass', 'Survived']].head(10).to_string(index=False))

# ──────────────────────────────────────────────────────────
# 4. GROUP DATA AND COMPUTE MEAN
# ──────────────────────────────────────────────────────────
print("\n\n--- Group by Pclass → Mean Survival Rate ---")
print(df.groupby('Pclass')['Survived'].mean().round(3).rename("Survival Rate"))

print("\n--- Group by Sex → Mean Survival Rate ---")
print(df.groupby('Sex')['Survived'].mean().round(3).rename("Survival Rate"))

print("\n--- Group by Pclass + Sex → Mean Survival Rate ---")
print(df.groupby(['Pclass', 'Sex'])['Survived'].mean().round(3).rename("Survival Rate"))

print("\n--- Group by AgeGroup → Mean Fare & Survival Rate ---")
group = df.groupby('AgeGroup', observed=True)[['Fare', 'Survived']].mean().round(3)
group.columns = ['Avg Fare', 'Survival Rate']
print(group)

print("""
Key Insights from Grouping:
  • 1st class survival rate (~63%) >> 3rd class (~24%) — wealth saved lives
  • Female survival rate (~74%) >> male (~19%) — "women and children first"
  • Children (Age < 12) had highest survival rate among age groups
""")
