"""
BioSymphony — Generate All Visualizations
==========================================
Runs all data generation + visualization in one script.
Saves every plot to figs/ with print confirmation.

Usage:
    python generate_all_visualizations.py
"""
import os
import sys
import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use('Agg')

os.makedirs('figs', exist_ok=True)
os.makedirs('results', exist_ok=True)

print("=" * 60)
print("  BioSymphony — Comprehensive Visualization Generation")
print("=" * 60)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. Phase Predictor: Confusion Matrix + Feature Importances
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[1/5] Phase Predictor — Confusion Matrix + Feature Importances")

from prototypes.phase_predictor_toy import build_dataset, extract_features, PHASES
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

np.random.seed(0)
X, y = build_dataset(samples_per_phase=300)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

report_text = classification_report(y_test, y_pred, target_names=PHASES)
print(report_text)

# Save classification report as text
with open("results/phase_predictor_classification_report.txt", "w") as f:
    f.write("BioSymphony Phase Predictor — Classification Report\n")
    f.write("=" * 50 + "\n")
    f.write(f"Model: RandomForestClassifier (n_estimators=100)\n")
    f.write(f"Dataset: Synthetic, 300 samples/phase, 4 phases, 8 genes, 10 timesteps\n")
    f.write(f"Train/Test Split: 80/20, stratified\n\n")
    f.write(report_text)
print("  Saved: results/phase_predictor_classification_report.txt")

from src.biosymphony.visualization import plot_confusion, plot_feature_importances
plot_confusion(y_test, y_pred, labels=PHASES, output_path="figs/confusion_matrix_phase_predictor.png")

# Feature names
n_genes = 8
feat_names = []
for g in range(n_genes):
    feat_names += [f'G{g}_last', f'G{g}_mean', f'G{g}_slope']
feat_names += ['global_mean', 'global_std']
plot_feature_importances(clf.feature_importances_, feat_names, output_path="figs/feature_importances.png")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. Phase Space Trajectories (PCA)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[2/5] Phase Space Trajectories (PCA-Reduced)")
from src.biosymphony.visualization import plot_trajectories
plot_trajectories(X_test, y_test, output_path="figs/phase_space_trajectories.png")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. RL Training Reward Curve
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[3/5] RL Agent — Training Reward Curve")
from prototypes.antithesis_rl_toy import train_q_learning, run_policy, HEALTHY_STATE, random_initial_state

np.random.seed(42)
Q, episode_rewards = train_q_learning(episodes=2000)

from src.biosymphony.visualization import plot_rewards
plot_rewards(episode_rewards, output_path="figs/rl_training_reward_curve.png")

# Save RL summary
with open("results/rl_training_summary.txt", "w") as f:
    f.write("BioSymphony RL Agent — Training Summary\n")
    f.write("=" * 50 + "\n")
    f.write(f"Algorithm: Tabular Q-Learning\n")
    f.write(f"Episodes: 2000\n")
    f.write(f"State space: 5x5x5 discrete (misfolded, oxidative, inflammation)\n")
    f.write(f"Actions: 5 (no-op, boost_chaperone, antioxidant, anti_inflammatory, silence_mutant)\n")
    f.write(f"Alpha: 0.5, Gamma: 0.95, Epsilon: 0.2\n\n")
    f.write("Greedy Policy Evaluation (5 random starts):\n")
    np.random.seed(99)
    for i in range(5):
        start = random_initial_state()
        traj, total, acts = run_policy(Q, start)
        converged = traj[-1] == HEALTHY_STATE
        f.write(f"  Start {start} -> reward={total:.2f} {'RECOVERED' if converged else 'partial'} steps={len(acts)}\n")
print("  Saved: results/rl_training_summary.txt")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. Pipeline Recovery Trajectories (multiple samples)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[4/5] Pipeline Recovery Trajectories (3 samples)")
from src.biosymphony.visualization import plot_recovery

PHASE_TO_STATE = {
    'incubation': (1, 1, 0),
    'escalation': (3, 2, 2),
    'plateau':    (2, 3, 3),
    'decline':    (1, 2, 4),
}
ACTIONS_LIST = ['no-op', 'boost_chaperone', 'antioxidant', 'anti_inflammatory', 'silence_mutant']

sample_configs = [
    ("sample_escalation", (3, 2, 2)),
    ("sample_plateau", (2, 3, 3)),
    ("sample_decline", (1, 2, 4)),
]

for sample_id, initial_state in sample_configs:
    state = initial_state
    trajectory = [list(state)]
    actions_taken = []
    for step in range(20):
        action = int(np.argmax(Q[state[0], state[1], state[2]]))
        mp, ox, inf_ = state
        if action == 0:
            mp = min(4, mp + int(np.random.rand() < 0.2))
            ox = min(4, ox + int(np.random.rand() < 0.2))
            inf_ = min(4, inf_ + int(np.random.rand() < 0.1))
        elif action == 1:
            mp = max(0, mp - 1)
        elif action == 2:
            ox = max(0, ox - 1)
        elif action == 3:
            inf_ = max(0, inf_ - 1)
        elif action == 4:
            mp = max(0, mp - 2)
            inf_ = min(4, inf_ + int(np.random.rand() < 0.1))
        state = (mp, ox, inf_)
        trajectory.append(list(state))
        actions_taken.append(ACTIONS_LIST[action])
        if state == (0, 0, 0):
            break
    
    plot_recovery(trajectory, sample_id, f"figs/recovery_{sample_id}.png", actions=actions_taken)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. Summary
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[5/5] Listing all generated outputs")
print("\n  figs/:")
for f in sorted(os.listdir("figs")):
    size = os.path.getsize(f"figs/{f}")
    print(f"    {f}  ({size/1024:.1f} KB)")

print("\n  results/:")
for f in sorted(os.listdir("results")):
    size = os.path.getsize(f"results/{f}")
    print(f"    {f}  ({size/1024:.1f} KB)")

print("\n" + "=" * 60)
print("  All visualizations generated successfully.")
print("=" * 60)
