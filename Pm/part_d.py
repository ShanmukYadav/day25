# ============================================================
# Week 05 · Day 25 — PM Session
# Part D: AI-Augmented Task (10%)
# Prompt: "Explain types of machine learning with real-world examples."
# ============================================================

print("=" * 65)
print(" PART D — AI-AUGMENTED TASK")
print("=" * 65)

print("""
PROMPT USED:
────────────
  "Explain types of machine learning with real-world examples."

════════════════════════════════════════════════════════════════
AI OUTPUT (documented below)
════════════════════════════════════════════════════════════════

The AI provided the following structured explanation:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE 1 — SUPERVISED LEARNING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  "Supervised learning uses labeled data to train models.
   The model learns to map inputs to outputs."

  AI-provided examples:
    1. Email spam filter: input=email, output=spam/not spam
    2. House price prediction: input=features, output=price
    3. Handwritten digit recognition: input=image, output=digit

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE 2 — UNSUPERVISED LEARNING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  "Unsupervised learning finds patterns in data without labels.
   The model discovers hidden structure on its own."

  AI-provided examples:
    1. Customer segmentation using K-Means clustering
    2. Topic modeling in news articles
    3. Anomaly detection in network traffic

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE 3 — REINFORCEMENT LEARNING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  "An agent learns by interacting with an environment and
   receiving rewards or penalties for its actions."

  AI-provided examples:
    1. Game-playing AI (AlphaGo, OpenAI Dota 2 bot)
    2. Robotic arm learning to pick up objects
    3. Self-driving car navigation

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE 4 — SEMI-SUPERVISED LEARNING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  "Uses a small labeled dataset plus a large unlabeled dataset."

  AI-provided example:
    1. Medical image classification with few labeled scans
    2. Sentiment analysis with limited labeled reviews
""")

print("=" * 65)
print("EVALUATION OF AI OUTPUT")
print("=" * 65)
print("""
  Category            │ AI Statement                  │ Verdict │ Notes
  ────────────────────────────────────────────────────────────────────────────
  Supervised Def.     │ Learn from labeled data       │ ✅ Correct │ Accurate
  Supervised Ex 1     │ Email spam filter             │ ✅ Correct │ Classic example
  Supervised Ex 2     │ House price prediction        │ ✅ Correct │ Correct regression
  Supervised Ex 3     │ Handwriting recognition       │ ✅ Correct │ Multi-class classify
  ────────────────────────────────────────────────────────────────────────────
  Unsupervised Def.   │ No labels, find structure     │ ✅ Correct │ Accurate definition
  Unsupervised Ex 1   │ Customer segmentation         │ ✅ Correct │ Best classic example
  Unsupervised Ex 2   │ Topic modeling (NLP)          │ ✅ Correct │ Good advanced example
  Unsupervised Ex 3   │ Anomaly detection             │ ✅ Correct │ Also used in supervised
  ────────────────────────────────────────────────────────────────────────────
  RL Def.             │ Agent, environment, rewards   │ ✅ Correct │ Correct RL framing
  RL Ex 1             │ AlphaGo game AI               │ ✅ Correct │ Most cited RL example
  RL Ex 2             │ Robotic arm manipulation      │ ✅ Correct │ Good real-world RL
  RL Ex 3             │ Self-driving car              │ ✅ Correct │ Partially RL + supervised
  ────────────────────────────────────────────────────────────────────────────
  Semi-Supervised     │ Small labeled + large unlabeled│ ✅ Correct│ Definition is accurate
  Semi-Supervised Ex  │ Medical image classification  │ ✅ Correct │ Perfect use case

OVERALL VERDICT: 14/14 statements verified as correct ✅

WHAT AI GOT RIGHT:
  ✅ Clean 3-type taxonomy (Supervised / Unsupervised / RL)
  ✅ All real-world examples were accurate and relevant
  ✅ Correctly included Semi-Supervised as a bonus category
  ✅ Used intuitive framing ("agent learns by trying")

WHAT AI MISSED / NEEDS CLARIFICATION:
  ⚠️  Anomaly detection was listed under Unsupervised — this is partially
       correct, but anomaly detection can also be done with Supervised
       methods if labels are available (e.g., labeled fraud transactions).
       AI should have noted both approaches.

  ⚠️  Self-Supervised Learning was NOT mentioned by the AI.
       This is increasingly important (GPT, BERT, Claude all use it).
       The model generates its own pseudo-labels from raw data.

  ⚠️  Self-driving cars use a COMBINATION of Supervised (vision detection)
       + Reinforcement (path planning). AI oversimplified by listing it
       purely under RL.

WHAT WE ADDED BEYOND AI:
  • Self-Supervised Learning category (modern LLMs like GPT)
  • Clarification that anomaly detection spans both supervised + unsupervised
  • Detailed RL components: Agent, State, Action, Reward, Policy
  • Quantitative comparison table (Regression vs Classification metrics)
  • Coding examples for feature/target split (Part C, Q2)
""")

# ── Summary Table ─────────────────────────────────────────
import pandas as pd

eval_data = {
    'ML Type':          ['Supervised', 'Unsupervised', 'Reinforcement', 'Semi-Supervised', 'Self-Supervised'],
    'AI Mentioned':     ['✅ Yes',     '✅ Yes',        '✅ Yes',         '✅ Yes',           '❌ No'],
    'Correctness':      ['✅ Correct', '⚠️ Mostly',    '⚠️ Mostly',     '✅ Correct',       'N/A'],
    'Examples Quality': ['Excellent',  'Good',          'Good',           'Good',             'Missing'],
}

eval_df = pd.DataFrame(eval_data)
print("\n--- AI Output Evaluation Summary ---")
print(eval_df.to_string(index=False))

print("""
CONCLUSION:
  The AI output was a strong starting point — covering 4 of 5 ML types
  with accurate definitions and good examples.
  
  Self-Supervised Learning was missing, and two examples (anomaly detection,
  self-driving) were slightly oversimplified.
  
  Recommendation: Always use AI output as a DRAFT — verify examples with
  current literature and expand with edge cases and nuances.
""")
