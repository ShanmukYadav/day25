# ============================================================
# Week 05 · Day 25 — PM Session
# Part C: Interview Ready (20%)
# Q1: Types of ML | Q2: Coding | Q3: Regression vs Classification
# ============================================================

import pandas as pd
import numpy as np

print("=" * 65)
print(" PART C — INTERVIEW READY")
print("=" * 65)

# ──────────────────────────────────────────────────────────
# Q1 — What are the types of Machine Learning?
# ──────────────────────────────────────────────────────────
print("""
Q1 — What are the types of Machine Learning?
─────────────────────────────────────────────

ANSWER:

Machine Learning is broadly divided into 3 main types,
with 2 additional modern types becoming increasingly important:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. SUPERVISED LEARNING
   ─────────────────
   Definition:
     Learns from LABELED data (input-output pairs are provided).
     The model learns a mapping from input X → output y.

   Sub-types:
     • Regression     → predict a continuous number
     • Classification → predict a discrete category

   Real-world Examples:
     • Email spam detection (input: email text → output: spam/ham)
     • House price prediction (input: features → output: price)
     • Medical diagnosis (input: symptoms → output: disease name)
     • Loan approval (input: financial data → output: approve/reject)

   Common Algorithms:
     Linear Regression, Logistic Regression, Decision Trees,
     Random Forest, SVM, XGBoost, Neural Networks

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

2. UNSUPERVISED LEARNING
   ─────────────────────
   Definition:
     Learns from UNLABELED data. No outputs are given.
     The model finds hidden patterns or structure on its own.

   Sub-types:
     • Clustering              → group similar data points
     • Dimensionality Reduction → compress features
     • Association Rules       → find co-occurrence patterns

   Real-world Examples:
     • Customer segmentation (group shoppers by behavior)
     • Anomaly/fraud detection (identify unusual transactions)
     • Topic modeling (find themes in news articles)
     • Gene expression analysis (group similar genes)

   Common Algorithms:
     K-Means, DBSCAN, Hierarchical Clustering, PCA, t-SNE,
     Autoencoders, Apriori

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

3. REINFORCEMENT LEARNING
   ───────────────────────
   Definition:
     An AGENT interacts with an ENVIRONMENT, takes ACTIONS,
     and receives REWARDS (+) or PENALTIES (−).
     The agent learns to maximise cumulative reward over time.

   Key Components:
     Agent     → the learner/decision-maker
     Environment → the world the agent interacts with
     State     → current situation of the agent
     Action    → what the agent does
     Reward    → feedback signal from the environment
     Policy    → strategy that maps states to actions

   Real-world Examples:
     • Game-playing AI (AlphaGo beats human champions)
     • Self-driving cars (learn to navigate safely)
     • Robotic manipulation (learn to grasp objects)
     • Algorithmic trading (maximise portfolio returns)

   Common Algorithms:
     Q-Learning, Deep Q-Network (DQN), PPO, A3C, DDPG

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

4. SEMI-SUPERVISED LEARNING (Bonus)
   ──────────────────────────────────
   Uses a SMALL amount of labeled data + LARGE amount of unlabeled data.
   Practical when labeling is expensive (e.g., medical imaging).
   Example: Label a few thousand X-rays, use millions of unlabeled ones.

5. SELF-SUPERVISED LEARNING (Bonus)
   ──────────────────────────────────
   The model generates its OWN labels from the raw data structure.
   Foundation of modern Large Language Models (GPT, Claude, BERT).
   Example: predict the next word in a sentence → learns language itself.
""")

# ──────────────────────────────────────────────────────────
# Q2 — Coding: Separate features and target from dataset
# ──────────────────────────────────────────────────────────
print("Q2 — Write code to separate features and target from a dataset")
print("────────────────────────────────────────────────────────────────\n")

# Build a sample dataset
data = {
    'HoursStudied':  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'AttendancePct': [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    'Assignments':   [2, 3, 4, 5, 6, 6, 7, 8, 9, 10],
    'PrevScore':     [35, 42, 50, 55, 60, 65, 70, 75, 82, 90],
    'Passed':        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]    # TARGET
}

df = pd.DataFrame(data)

print("Full dataset:")
print(df.to_string(index=True))

# ── Method 1: using drop() ────────────────────────────────
print("\n# Method 1 — Using drop()")
print("# ─────────────────────────────────────────────")
print("# X = df.drop(columns=['Passed'])")
print("# y = df['Passed']")
X = df.drop(columns=['Passed'])
y = df['Passed']
print(f"\nX (Features) — shape {X.shape}:")
print(X.to_string(index=True))
print(f"\ny (Target) — shape {y.shape}:")
print(y.to_frame().to_string(index=True))

# ── Method 2: using iloc ─────────────────────────────────
print("\n# Method 2 — Using iloc (position-based)")
print("# ─────────────────────────────────────────────")
print("# X = df.iloc[:, :-1]   # all columns except last")
print("# y = df.iloc[:, -1]    # only the last column")
X2 = df.iloc[:, :-1]
y2 = df.iloc[:, -1]
print(f"\nX shape: {X2.shape} | y shape: {y2.shape}")

# ── Verification ─────────────────────────────────────────
print(f"\n✅ Feature columns : {X.columns.tolist()}")
print(f"✅ Target column   : {y.name}")
print(f"✅ X shape         : {X.shape}  ({X.shape[0]} rows, {X.shape[1]} features)")
print(f"✅ y shape         : {y.shape}  ({y.shape[0]} labels)")

# ──────────────────────────────────────────────────────────
# Q3 — Difference between Regression and Classification
# ──────────────────────────────────────────────────────────
print("""
Q3 — What is the difference between Regression and Classification?
───────────────────────────────────────────────────────────────────

ANSWER:

  ┌─────────────────────┬──────────────────────────┬──────────────────────────┐
  │ Feature             │ Regression               │ Classification           │
  ├─────────────────────┼──────────────────────────┼──────────────────────────┤
  │ Output type         │ Continuous number        │ Discrete category        │
  │ Example output      │ 42.5, ₹3,50,000, 98.6°F │ Spam, Fraud, Disease     │
  │ Goal                │ Predict exact value      │ Predict which class      │
  │ Target variable     │ Float or integer         │ String or integer label  │
  │ Evaluation metrics  │ MAE, MSE, RMSE, R²       │ Accuracy, F1, AUC-ROC   │
  │ Loss function       │ Mean Squared Error       │ Cross-Entropy Loss       │
  │ Algorithm examples  │ Linear Reg, XGBoost Reg  │ Logistic Reg, SVM, RF   │
  │ Output layer (NN)   │ Linear activation        │ Sigmoid / Softmax        │
  ├─────────────────────┼──────────────────────────┼──────────────────────────┤
  │ Real example 1      │ Predict house price      │ Detect spam email        │
  │ Real example 2      │ Forecast temperature     │ Diagnose disease         │
  │ Real example 3      │ Estimate delivery time   │ Identify customer churn  │
  └─────────────────────┴──────────────────────────┴──────────────────────────┘

KEY INSIGHT:
  Look at the TARGET VARIABLE to decide:
    • If it is a NUMBER with meaningful range  → REGRESSION
    • If it is a LABEL from a fixed set        → CLASSIFICATION

  Example:
    ❓ "Predict if a student passes the exam"
       Output: Pass / Fail  → CLASSIFICATION (2 discrete classes)

    ❓ "Predict a student's exam score"
       Output: 87.5        → REGRESSION (continuous number)

  Same domain, completely different ML problem type — the OUTPUT decides.
""")
