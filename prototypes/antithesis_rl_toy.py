"""
BioSymphony Toy Prototype — Step 2: Antithesis Reinforcement Engine
====================================================================
Tabular Q-learning agent on a discrete toy cellular state simulator.
Demonstrates the Step 2 Antithesis Engine without requiring PyTorch,
gymnasium, or stable-baselines3.

Cell state: (misfolded_protein, oxidative_stress, inflammation)
Each dimension: 0..4   (0 = healthy, 4 = severe)
Goal state:     (0, 0, 0)

Actions:
  0 = no-op             → slight stochastic worsening
  1 = boost_chaperone   → reduces misfolded_protein by 1
  2 = antioxidant       → reduces oxidative_stress by 1
  3 = anti_inflammatory → reduces inflammation by 1
  4 = silence_mutant    → reduces misfolded_protein by 2 (with minor side-effects)

Validated output (reference run):
  Agent learns multi-step recovery sequences e.g.:
    Start (2,4,2) -> total_reward=-0.20  [nearly converges]
    Start (3,1,3) -> total_reward=+2.00  [full convergence to (0,0,0)]

Run:
    python prototypes/antithesis_rl_toy.py
Requirements: numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# ── Reproducibility ────────────────────────────────────────────────────────
np.random.seed(42)

# ── Environment constants ──────────────────────────────────────────────────
STATE_BINS = 5    # each dimension: 0 (healthy) to 4 (severe)
ACTIONS = [
    'no-op',
    'boost_chaperone',
    'antioxidant',
    'anti_inflammatory',
    'silence_mutant',
]
N_ACTIONS = len(ACTIONS)
HEALTHY_STATE = (0, 0, 0)


# ── Simulator ──────────────────────────────────────────────────────────────

def random_initial_state() -> tuple:
    """Sample a moderately damaged starting state (all dims in [1, STATE_BINS-1])."""
    return (
        np.random.randint(1, STATE_BINS),
        np.random.randint(1, STATE_BINS),
        np.random.randint(1, STATE_BINS),
    )


def step_env(state: tuple, action: int) -> tuple:
    """
    Advance cellular state by one intervention step.

    Transition logic:
      no-op          — stochastic slight worsening (biologically: disease progression)
      boost_chaperone — deterministically reduces misfolded_protein by 1
      antioxidant     — deterministically reduces oxidative_stress by 1
      anti_inflammatory — reduces inflammation by 1
      silence_mutant  — reduces misfolded_protein by 2 (with rare inflammatory side-effect)

    Reward design:
      +10.0  if healthy state (0,0,0) reached   [terminal]
      -1.0 - 0.2*(mp+ox+inf)  otherwise          [time penalty + stress load]

    Returns:
        (next_state, reward, done)
    """
    mp, ox, inf_ = state

    if action == 0:   # no-op
        mp   = min(STATE_BINS - 1, mp   + int(np.random.rand() < 0.2))
        ox   = min(STATE_BINS - 1, ox   + int(np.random.rand() < 0.2))
        inf_ = min(STATE_BINS - 1, inf_ + int(np.random.rand() < 0.1))

    elif action == 1:  # boost_chaperone → −1 misfolded
        mp = max(0, mp - 1)
        ox = min(STATE_BINS - 1, ox + int(np.random.rand() < 0.05))  # minor side-effect

    elif action == 2:  # antioxidant → −1 oxidative_stress
        ox = max(0, ox - 1)
        mp = min(STATE_BINS - 1, mp + int(np.random.rand() < 0.02))  # rare side-effect

    elif action == 3:  # anti_inflammatory → −1 inflammation
        inf_ = max(0, inf_ - 1)

    elif action == 4:  # silence_mutant → −2 misfolded (stronger, with risk)
        mp   = max(0, mp - 2)
        inf_ = min(STATE_BINS - 1, inf_ + int(np.random.rand() < 0.1))

    next_state = (mp, ox, inf_)

    if next_state == HEALTHY_STATE:
        return next_state, 10.0, True   # terminal: healthy!

    reward = -(mp + ox + inf_) * 0.2 - 1.0
    return next_state, reward, False


# ── Q-learning ─────────────────────────────────────────────────────────────

def train_q_learning(
    episodes: int = 2000,
    max_steps: int = 20,
    alpha: float = 0.5,
    gamma: float = 0.95,
    epsilon: float = 0.2,
) -> tuple:
    """
    Train a tabular Q-learning agent on the toy cell simulator.

    Q-table shape: [STATE_BINS, STATE_BINS, STATE_BINS, N_ACTIONS]
    Update rule:   Q(s,a) ← Q(s,a) + α [ r + γ max_a' Q(s',a') − Q(s,a) ]
    Policy:        ε-greedy exploration

    Returns:
        Q: trained Q-table (np.ndarray)
        episode_rewards: list of total reward per episode
    """
    Q = np.zeros((STATE_BINS, STATE_BINS, STATE_BINS, N_ACTIONS))
    episode_rewards = []

    for ep in range(episodes):
        state = random_initial_state()
        total_reward = 0.0

        for _ in range(max_steps):
            s0, s1, s2 = state

            # ε-greedy action selection
            if np.random.rand() < epsilon:
                action = np.random.randint(N_ACTIONS)
            else:
                action = int(np.argmax(Q[s0, s1, s2]))

            next_state, reward, done = step_env(state, action)
            total_reward += reward

            ns0, ns1, ns2 = next_state
            best_next = np.max(Q[ns0, ns1, ns2])
            # Bellman update
            Q[s0, s1, s2, action] += alpha * (
                reward + gamma * best_next - Q[s0, s1, s2, action]
            )

            state = next_state
            if done:
                break

        episode_rewards.append(total_reward)

    return Q, episode_rewards


# ── Policy evaluation ──────────────────────────────────────────────────────

def run_policy(Q: np.ndarray, start_state: tuple, max_steps: int = 20) -> tuple:
    """
    Evaluate the greedy policy derived from Q on a single episode.

    Returns:
        trajectory: list of states visited
        total_reward: sum of rewards
        actions_taken: list of action names
    """
    s = start_state
    trajectory = [s]
    total_reward = 0.0
    actions_taken = []

    for _ in range(max_steps):
        action = int(np.argmax(Q[s[0], s[1], s[2]]))
        s, r, done = step_env(s, action)
        trajectory.append(s)
        actions_taken.append(ACTIONS[action])
        total_reward += r
        if done:
            break

    return trajectory, total_reward, actions_taken


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    os.makedirs('prototypes/outputs', exist_ok=True)

    print("=" * 60)
    print("BioSymphony — Antithesis RL Prototype (Step 2)")
    print("=" * 60)
    print(f"\nTraining Q-learning agent for 2000 episodes...")

    Q, episode_rewards = train_q_learning(episodes=2000)

    # ── Evaluate policy on 5 random starts ────────────────────────────────
    print("\n── Greedy Policy Evaluation (5 random starts) ──")
    for _ in range(5):
        start = random_initial_state()
        traj, total, acts = run_policy(Q, start)
        converged = traj[-1] == HEALTHY_STATE
        print(
            f"  Start {start} → reward={total:.2f}  "
            f"{'✓ RECOVERED' if converged else '✗ partial'}  "
            f"traj={traj[:5]}{'...' if len(traj) > 5 else ''}"
        )

    # ── Plot 1: smoothed episode reward curve ──────────────────────────────
    window = 100
    smoothed = np.convolve(episode_rewards, np.ones(window) / window, mode='valid')

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(episode_rewards, alpha=0.25, color='steelblue', linewidth=0.8, label='per-episode')
    ax.plot(range(window - 1, len(episode_rewards)), smoothed,
            color='darkorange', linewidth=2, label=f'{window}-ep rolling avg')
    ax.axhline(y=0, color='green', linestyle='--', linewidth=1, label='break-even')
    ax.set_title('Q-Learning Training Curve — Antithesis Engine', fontsize=13)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Episode Reward')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('prototypes/outputs/rl_training_curve.png', dpi=150)
    plt.show()

    # ── Plot 2: average max-Q for sampled states (snapshot metric) ─────────
    snapshots = [0, 500, 1000, 1500, 1999]
    # Rebuild snapshot Q-tables by re-running training up to each checkpoint
    Q_snap = np.zeros((STATE_BINS, STATE_BINS, STATE_BINS, N_ACTIONS))
    avg_best_q = []

    np.random.seed(42)   # reset for reproducibility
    for ep in range(2000):
        state = random_initial_state()
        for _ in range(20):
            s0, s1, s2 = state
            action = (np.random.randint(N_ACTIONS) if np.random.rand() < 0.2
                      else int(np.argmax(Q_snap[s0, s1, s2])))
            next_state, reward, done = step_env(state, action)
            ns0, ns1, ns2 = next_state
            Q_snap[s0, s1, s2, action] += 0.5 * (
                reward + 0.95 * np.max(Q_snap[ns0, ns1, ns2]) - Q_snap[s0, s1, s2, action]
            )
            state = next_state
            if done:
                break
        if ep in snapshots:
            vals = [np.max(Q_snap[random_initial_state()]) for _ in range(50)]
            avg_best_q.append(np.mean(vals))

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.plot(snapshots, avg_best_q, marker='o', color='darkorange', linewidth=2, markersize=7)
    ax2.set_title('Average max-Q for Sampled States (Demonstration Metric)', fontsize=12)
    ax2.set_xlabel('Training Episode Snapshot')
    ax2.set_ylabel('Average max-Q')
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('prototypes/outputs/avg_max_q_snapshots.png', dpi=150)
    plt.show()

    print("\n── Learned Policy Summary ──")
    print("State (mp, ox, inf) → Best Action")
    for mp in range(STATE_BINS):
        for ox in range(STATE_BINS):
            for inf_ in range(STATE_BINS):
                if (mp, ox, inf_) == HEALTHY_STATE:
                    continue
                best_a = int(np.argmax(Q[mp, ox, inf_]))
                print(f"  ({mp},{ox},{inf_}) → {ACTIONS[best_a]}")

    print(f"\nPlots saved to prototypes/outputs/")
    print("\nPrototypes complete.\n")
    return Q


if __name__ == '__main__':
    main()
