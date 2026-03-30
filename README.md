# 📘 Week 05 · Day 25 — Assignment

**Program:** PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
**Week:** 05 | **Day:** 25 | **Duration:** 60–75 min per session
**Submission:** LMS + GitHub Repository Link

---

## 📁 Repository Structure

```
week05_day25/
│
├── am_session/
│   ├── part_a.py        ← Basic Exploration, Data Cleaning, Statistics, Categorical Analysis
│   ├── part_b.py        ← Filtering, New Columns, Sorting, GroupBy
│   ├── part_c.py        ← Interview Q&A + Coding
│   └── part_d.py        ← AI Prompt, Output, Evaluation
│
├── pm_session/
│   ├── part_a.py        ← ML Type Classification, Regression vs Classification, DataFrame split
│   ├── part_b.py        ← Regression + Classification examples with Input/Output/Use Case
│   ├── part_c.py        ← Interview Q&A + Coding
│   └── part_d.py        ← AI Prompt, Output, Evaluation
│
└── README.md
```

---

## 🛠️ Setup & How to Run

```bash
pip install pandas numpy
```

Run any file individually:

```bash
python am_session/part_a.py
python am_session/part_b.py
python am_session/part_c.py
python am_session/part_d.py

python pm_session/part_a.py
python pm_session/part_b.py
python pm_session/part_c.py
python pm_session/part_d.py
```

> **Note:** AM session files fetch the Titanic dataset from a public URL. Requires internet access.  
> To use a local file instead: `df = pd.read_csv("titanic.csv")`

---

---

# 🌅 AM SESSION — EDA & Pandas

**Topic:** Exploratory Data Analysis (EDA) using Pandas  
**Dataset:** Titanic (891 rows × 12 columns)

---

## Part A — Concept Application (40%)

### What We Did

**Part A covers the four core EDA skills every data scientist must know.**

---

### 1. Basic Exploration

Before doing any analysis, we always start by understanding what the data looks like.

```python
df.head()     # See first 5 rows
df.tail()     # See last 5 rows
df.shape      # (891, 12) — 891 passengers, 12 columns
df.columns    # ['PassengerId', 'Survived', 'Pclass', 'Name', 'Sex', 'Age', ...]
df.dtypes     # Check type of each column (int64, float64, object)
```

**Why this matters:** You learn the scale of the data and what columns you have to work with. A mismatched dtype (e.g., age stored as string) would break your entire analysis silently.

---

### 2. Data Cleaning

The Titanic dataset has missing values in three columns: `Age`, `Embarked`, and `Cabin`.

```python
df.isnull().sum()
# Age       177 missing  (20%)
# Embarked    2 missing  (<1%)
# Cabin     687 missing  (77%)
```

**Decisions made:**

| Column | Strategy | Reason |
|--------|----------|--------|
| `Age` | Fill with **median** | Median is robust to outliers; a few very old/young passengers won't skew it |
| `Embarked` | Fill with **mode** | Only 2 values missing; safest is to use the most common port (Southampton) |
| `Cabin` | **Drop** the column | 77% missing — not enough data to fill meaningfully |

```python
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)
```

**Why not use mean for Age?** A few outliers (e.g., a 70-year-old passenger) can pull the mean up, giving a misleading fill value. The median is the safer choice.

---

### 3. Descriptive Statistics

```python
df.describe()
```

| Stat | Age | Fare | Survived |
|------|-----|------|----------|
| mean | 29.4 | 32.2 | 0.38 |
| std | 13.0 | 49.7 | 0.49 |
| min | 0.4 | 0.0 | 0 |
| max | 80.0 | 512.3 | 1 |

**Interpretations:**
- **Mean Age ≈ 29** → average passenger was in their late 20s
- **Std Fare = 49.7** → huge spread in ticket prices — massive class gap
- **Survived mean = 0.38** → only 38% survived (class imbalance in our target)
- **Max Fare = £512** → some first-class tickets were astronomically expensive

**Skew check:** Fare mean (32) >> median (14) → right-skewed distribution. A few extremely expensive tickets pull the mean up. This is important — models like Linear Regression assume normality.

---

### 4. Categorical Analysis

```python
df['Sex'].value_counts()
# male      577
# female    314

df['Pclass'].value_counts()
# 3    491  ← majority of passengers were 3rd class
# 1    216
# 2    184
```

**Why frequency counts matter:** Before building a classification model, we check if our categories are balanced. If 95% of emails are "not spam" and only 5% are "spam", a model that always predicts "not spam" gets 95% accuracy — but it's useless. Knowing category distribution prevents this trap.

---

## Part B — Stretch Problem (30%)

### What We Did

**Part B goes beyond basic exploration into practical data manipulation.**

---

### 1. Filter with Multiple Conditions

```python
filtered = df[
    (df['Survived'] == 1) &
    (df['Sex'] == 'female') &
    (df['Pclass'] == 1) &
    (df['Age'] > 30)
]
```

Each condition uses `&` (AND) to combine filters. Use `|` for OR. Always wrap each condition in parentheses — Python operator precedence requires it.

---

### 2. Create New Columns

```python
# Bin Age into categories
df['AgeGroup'] = pd.cut(df['Age'],
    bins=[0, 12, 18, 35, 60, 100],
    labels=['Child', 'Teen', 'YoungAdult', 'MiddleAged', 'Senior'])

# Derive IsAlone from existing columns
df['IsAlone'] = ((df['SibSp'] == 0) & (df['Parch'] == 0)).astype(int)
```

`pd.cut()` is the go-to tool for binning continuous values into named categories. This is **feature engineering** — creating new informative columns that may improve model performance.

---

### 3. Sort by Numerical Column

```python
df.sort_values('Fare', ascending=False).head(10)
```

Sorting by fare revealed the 10 most expensive tickets — all first-class passengers who paid £500+. Interesting finding: they had the highest survival rates.

---

### 4. Group and Compute Mean

```python
df.groupby('Pclass')['Survived'].mean()
# Pclass
# 1    0.630  ← 63% survival rate
# 2    0.473
# 3    0.242  ← only 24% survived

df.groupby('Sex')['Survived'].mean()
# female    0.742
# male      0.189
```

**Key insight:** "Women and children first" was real — female survival rate was 3.9x higher than male. First class survival was 2.6x higher than third class. These are strong predictive features for a model.

---

## Part C — Interview Ready (20%)

### Q1 — What is EDA? Why is it important?

EDA (Exploratory Data Analysis) is the process of examining a dataset using statistics and visualisation **before** building any model. It was introduced by statistician John W. Tukey in 1977.

**Why it's important:**
1. Catches data quality issues early (missing values, wrong types, duplicates)
2. Reveals patterns and relationships between variables
3. Guides feature engineering and model selection
4. Prevents "garbage in, garbage out" — bad data → bad model
5. Builds intuition about what the data represents

---

### Q2 — Filter rows where column value > average

```python
# General pattern
filtered = df[df['column'] > df['column'].mean()]

# Applied to Age
avg_age = df['Age'].mean()           # 29.4
above_avg = df[df['Age'] > avg_age]  # 437 rows
```

---

### Q3 — What insights can we get from `describe()`?

| Output | Tells You |
|--------|-----------|
| `count` | How many non-null values (spot missing data) |
| `mean` | Average — compare to median to detect skew |
| `std` | Spread — high std means wide value range |
| `min` | Smallest value — check for invalid data |
| `25%, 50%, 75%` | Quartiles — understand distribution shape |
| `max` | Largest value — spot potential outliers |

**IQR = 75% - 25%** → used to detect outliers: values beyond `Q3 + 1.5×IQR` are flagged.

---

## Part D — AI-Augmented Task (10%)

**Prompt:** *"Explain EDA steps using Pandas with examples."*

The AI provided a correct 8-step EDA pipeline. All steps were verified. One fix was identified:

| Issue | AI Said | Correct |
|-------|---------|---------|
| Correlation syntax | `df.corr()` | `df.corr(numeric_only=True)` |

The AI also missed `df.info()`, `df.duplicated()`, and IQR-based outlier detection — all of which were added to the solution.

---

---

# 🌆 PM SESSION — Types of Machine Learning

**Topic:** Types of ML · Regression · Classification  
**Dataset:** Custom-built DataFrames (student dataset, house prices, heart disease)

---

## Part A — Concept Application (40%)

### 1. Problem Identification

| Problem | Type | Reason |
|---------|------|--------|
| Spam detection using labeled emails | Supervised — Classification | Learns from labeled examples; output is a category |
| Customer grouping without labels | Unsupervised — Clustering | No labels; algorithm finds natural groups |
| Robot learning to walk via rewards | Reinforcement Learning | Trial-and-error; no dataset |
| House price prediction | Supervised — Regression | Labeled data; continuous numeric output |
| Product recommendations from history | Unsupervised — Collaborative Filtering | Pattern discovery without labels |

---

### 2. Regression vs Classification

**The rule is simple: look at the target variable (output).**

- **Continuous number** (₹52L, 23.5°C, 87.3%) → **Regression**
- **Discrete category** (Spam/Ham, Yes/No, Cat/Dog) → **Classification**

---

### 3. Create a DataFrame and Split X / y

```python
data = {
    'HoursStudied':  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'AttendancePct': [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    'Assignments':   [2, 3, 4, 5, 6, 6, 7, 8, 9, 10],
    'PrevScore':     [35, 42, 50, 55, 60, 65, 70, 75, 82, 90],
    'Passed':        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]    # TARGET
}
df = pd.DataFrame(data)

X = df.drop(columns=['Passed'])   # Features — inputs to model
y = df['Passed']                   # Target  — what we predict
```

This `X / y` split is the universal first step before any `sklearn` model.

---

## Part B — Stretch Problem (30%)

### Regression Example — House Price Prediction

| | |
|--|--|
| **Input (X)** | Area (sqft), Bedrooms, Bathrooms, Location Score, Age of House |
| **Output (y)** | Price in Lakhs — e.g., ₹52L, ₹89.3L (continuous number) |
| **Use Case** | Real estate platform auto-estimates fair market value |
| **Why Regression?** | Output is a continuous numeric value with meaningful range |
| **Algorithm** | Linear Regression, XGBoost Regressor, Random Forest |
| **Evaluation** | RMSE, MAE, R² |

---

### Classification Example — Heart Disease Risk

| | |
|--|--|
| **Input (X)** | Age, Cholesterol, Blood Pressure, Smoker (0/1), Diabetes History |
| **Output (y)** | 0 = Low Risk, 1 = High Risk (discrete binary category) |
| **Use Case** | Hospital system flags high-risk patients for early intervention |
| **Why Classification?** | Output is a fixed category — not a number |
| **Algorithm** | Logistic Regression, Random Forest, SVM |
| **Evaluation** | Accuracy, F1-Score, AUC-ROC |

---

## Part C — Interview Ready (20%)

### Q1 — Types of Machine Learning

| Type | Data Needed | Goal | Examples |
|------|-------------|------|---------|
| **Supervised** | Labeled (X + y pairs) | Predict output for new inputs | Spam filter, house prices, disease diagnosis |
| **Unsupervised** | Unlabeled (X only) | Discover hidden patterns | Customer segments, topic modeling, anomaly detection |
| **Reinforcement** | Reward signals | Maximise cumulative reward | AlphaGo, self-driving cars, robotics |
| **Semi-Supervised** | Mostly unlabeled + few labeled | Leverage large unlabeled data | Medical imaging with few labels |
| **Self-Supervised** | Raw data (auto-labeled) | Learn representations | GPT, BERT, Claude (LLMs) |

---

### Q2 — Separate Features and Target

```python
# Method 1 — drop() by column name (recommended)
X = df.drop(columns=['target_column'])
y = df['target_column']

# Method 2 — iloc by position
X = df.iloc[:, :-1]    # all columns except last
y = df.iloc[:, -1]     # only the last column
```

---

### Q3 — Regression vs Classification

| Feature | Regression | Classification |
|---------|-----------|----------------|
| Output | Continuous number | Discrete category |
| Example | ₹45L house price | Spam / Not Spam |
| Loss Function | Mean Squared Error | Cross-Entropy |
| Evaluation | RMSE, MAE, R² | Accuracy, F1, AUC-ROC |
| NN Output Layer | Linear | Sigmoid / Softmax |

**Golden Rule:** The OUTPUT TYPE decides — not the domain, not the algorithm.

---

## Part D — AI-Augmented Task (10%)

**Prompt:** *"Explain types of machine learning with real-world examples."*

| ML Type | AI Covered | Correctness | Notes |
|---------|-----------|-------------|-------|
| Supervised | ✅ Yes | ✅ Correct | All examples accurate |
| Unsupervised | ✅ Yes | ⚠️ Mostly | Anomaly detection oversimplified |
| Reinforcement | ✅ Yes | ⚠️ Mostly | Self-driving car is also supervised |
| Semi-Supervised | ✅ Yes | ✅ Correct | Good use case (medical imaging) |
| Self-Supervised | ❌ Missing | — | GPT/BERT/Claude not mentioned |

**Score: 14/15 points verified as correct.** Self-Supervised Learning was missing and was added manually. Two examples were noted as oversimplified.

---

## 📚 Key Concepts Reference

| Concept | Code | Session |
|---------|------|---------|
| Load CSV | `pd.read_csv("file.csv")` | AM |
| Preview | `df.head()`, `df.tail()` | AM |
| Shape & types | `df.shape`, `df.dtypes` | AM |
| Missing values | `df.isnull().sum()` | AM |
| Fill missing | `df['col'].fillna(value)` | AM |
| Summary stats | `df.describe()` | AM |
| Frequency count | `df['col'].value_counts()` | AM |
| Multi-filter | `df[(cond1) & (cond2)]` | AM |
| New column | `df['new'] = expression` | AM |
| Bin values | `pd.cut(df['col'], bins=[...])` | AM |
| Sort | `df.sort_values('col')` | AM |
| GroupBy | `df.groupby('col')['y'].mean()` | AM |
| Feature split | `X = df.drop(columns=['y'])` | PM |
| Target split | `y = df['target']` | PM |

---

## 🎯 Learning Outcomes

After this assignment you can:

1. ✅ Load, inspect, and clean any CSV dataset using Pandas
2. ✅ Compute and interpret descriptive statistics with `describe()`
3. ✅ Perform categorical analysis using `value_counts()` and `unique()`
4. ✅ Filter, sort, create columns, and group data with aggregations
5. ✅ Classify any real-world problem as Supervised / Unsupervised / Reinforcement Learning
6. ✅ Distinguish Regression (continuous output) from Classification (discrete output)
7. ✅ Build a clean `X` / `y` split ready for any scikit-learn model
8. ✅ Evaluate AI-generated code and identify gaps or errors

---

*Week 05 · Day 25 · PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar*
