# ============================================================
# Week 05 · Day 25 — AM Session
# Part D: AI-Augmented Task (10%)
# Prompt: "Explain EDA steps using Pandas with examples."
# ============================================================

print("=" * 65)
print(" PART D — AI-AUGMENTED TASK")
print("=" * 65)

print("""
PROMPT USED:
────────────
  "Explain EDA steps using Pandas with examples."

════════════════════════════════════════════════════════════════
AI OUTPUT (from Claude / ChatGPT — documented below)
════════════════════════════════════════════════════════════════

The AI responded with the following 8-step EDA pipeline:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 1 — Load the Data
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  import pandas as pd
  df = pd.read_csv("data.csv")

STEP 2 — Inspect Shape and Columns
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  print(df.shape)       # (rows, columns)
  print(df.dtypes)      # data type of each column
  print(df.columns)     # list of column names

STEP 3 — Preview the Data
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  print(df.head())      # first 5 rows
  print(df.tail())      # last 5 rows
  print(df.sample(5))   # 5 random rows (unbiased peek)

STEP 4 — Check for Missing Values
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  print(df.isnull().sum())        # count per column
  df['col'].fillna(df['col'].median(), inplace=True)   # fill
  df.dropna(subset=['col'])       # drop rows with null in col

STEP 5 — Summary Statistics
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  print(df.describe())            # numeric columns
  print(df.describe(include='O')) # categorical columns

STEP 6 — Categorical Analysis
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  print(df['col'].unique())         # unique values
  print(df['col'].value_counts())   # frequency count
  print(df['col'].nunique())        # number of unique values

STEP 7 — Correlation Analysis
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  print(df.corr(numeric_only=True))   # pairwise correlations

STEP 8 — Visualisation
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  import matplotlib.pyplot as plt
  import seaborn as sns
  df['col'].hist()                    # histogram
  sns.boxplot(data=df, x='col')       # boxplot for outliers
  sns.heatmap(df.corr(), annot=True)  # correlation heatmap
""")

print("=" * 65)
print("EVALUATION OF AI OUTPUT")
print("=" * 65)
print("""
  Step | AI Statement                        | Verdict  | Notes
  ─────────────────────────────────────────────────────────────────
  1    | pd.read_csv() to load data          | ✅ Correct | Standard approach
  2    | df.shape, df.dtypes, df.columns     | ✅ Correct | Essential first look
  3    | df.head(), df.tail(), df.sample()   | ✅ Correct | Good — sample() is underused
  4    | isnull().sum(), fillna, dropna      | ✅ Correct | Covered all main strategies
  5    | df.describe() for stats             | ✅ Correct | Solid explanation
  6    | value_counts(), unique(), nunique() | ✅ Correct | Complete categorical toolkit
  7    | df.corr(numeric_only=True)          | ✅ Correct | numeric_only=True is the
       |                                     |           | modern syntax (Pandas ≥1.5)
       |                                     |           | ⚠️ Older AI outputs use
       |                                     |           | df.corr() which is deprecated
  8    | hist(), boxplot(), heatmap()        | ✅ Correct | Right visualisations for EDA

OVERALL EVALUATION:
  The AI output was accurate, well-structured, and comprehensive.
  All 8 steps were correct and directly applicable.

  One important catch during verification:
    ❌ AI initially suggested:  df.corr()
    ✅ Correct modern usage:    df.corr(numeric_only=True)

  This is a common issue because many AI models were trained on
  older Pandas code. Always test AI-generated code before using it.

WHAT AI GOT RIGHT:
  • Logical step-by-step flow (load → inspect → clean → analyse)
  • Mentioned df.sample() which is often overlooked
  • Included both numeric AND object describe()
  • Suggested visualisation as the final EDA step

WHAT AI MISSED / COULD IMPROVE:
  • Did not mention checking for duplicate rows (df.duplicated())
  • Did not cover outlier detection with IQR method
  • Did not mention df.info() which shows dtypes + memory usage
  • No mention of class imbalance checking for classification targets
""")

# ── Bonus: Code that AI missed ────────────────────────────
import pandas as pd
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("--- df.info() — what AI forgot to mention ---")
df.info()

print(f"\n--- Duplicate rows: {df.duplicated().sum()} ---")

print("\n--- Outlier detection using IQR (Fare column) ---")
Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outliers = df[(df['Fare'] < lower) | (df['Fare'] > upper)]
print(f"  Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
print(f"  Bounds: [{lower:.2f}, {upper:.2f}]")
print(f"  Fare outliers detected: {len(outliers)} rows")
