"""
BioSymphony Toy Prototypes — Runner Script
==========================================
Runs both toy prototypes sequentially and prints a summary.

Usage:
    python prototypes/run_prototypes.py

Requirements: numpy, pandas, scikit-learn, matplotlib
No PyTorch / GPU required.
"""

import os
import sys

# Ensure src is importable when run from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

os.makedirs('prototypes/outputs', exist_ok=True)

print("\n" + "=" * 60)
print("  BioSymphony v2.0 — Toy Prototype Runner")
print("=" * 60)

# ── Step 1: Phase Predictor ────────────────────────────────────────────────
print("\n[1/2] Running Phase Predictor prototype (Step 1)...")
from prototypes.phase_predictor_toy import train_and_evaluate
clf, X_test, y_test, y_pred = train_and_evaluate()

from sklearn.metrics import accuracy_score
acc = accuracy_score(y_test, y_pred)
print(f"\n  ✓ Step 1 complete — Test Accuracy: {acc:.2%}")

# ── Step 2: Antithesis RL Engine ───────────────────────────────────────────
print("\n[2/2] Running Antithesis RL prototype (Step 2)...")
from prototypes.antithesis_rl_toy import main as run_rl
Q = run_rl()
print("  ✓ Step 2 complete — Q-table trained, policy evaluated.")

# ── Summary ────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  PROTOTYPE SUMMARY")
print("=" * 60)
print(f"  Step 1 Phase Predictor — Accuracy: {acc:.2%}")
print(f"  Step 2 Antithesis RL   — Q-table shape: {Q.shape}")
print(f"\n  Output plots saved to: prototypes/outputs/")
print("=" * 60 + "\n")
