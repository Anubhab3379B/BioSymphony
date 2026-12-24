# 🧬 BioSymphony v2.0 — Computational Disease Dynamics Platform

> A research-level computational biology system for modeling disease as a dynamical system in molecular phase space.

---

## ⚠️ Disclaimer

This is a **research-only** platform. All outputs are computational hypotheses. Nothing in this system constitutes medical advice, clinical guidance, or validated therapeutic recommendations. All biological analogs require experimental validation.

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run toy prototypes (no GPU, no large data needed)
python main.py prototypes

# Run full integration pipeline (Phase Predictor → RL → Recovery)
python main.py pipeline

# Project info
python main.py info
```

---

## 📁 Project Structure

```
BioSymphony/
├── main.py                         ← CLI entry point
├── pyproject.toml                  ← uv-managed dependencies
├── requirements.txt                ← pip fallback
├── Dockerfile                      ← Multi-stage container build
│
├── config/                         ← YAML configurations
│   ├── predictor_config.yaml       ← Phase Predictor hyperparameters
│   ├── rl_config.yaml              ← PPO agent & reward function
│   └── pipeline_config.yaml        ← GEO/TCGA data pipeline
│
├── docs/                           ← Documentation
│   ├── overview.md                 ← Scientific rationale & Waddington landscape
│   ├── glossary.md                 ← 30+ biological, ML, and tool terms
│   └── research_report.md          ← Master ~5000-word research document
│
├── architecture/
│   ├── system_architecture.md      ← Module map, APIs, infrastructure
│   └── data_flow.md                ← End-to-end data flow diagrams
│
├── src/                            ← Python source (production code)
│   ├── biosymphony/schemas.py      ← Pydantic data contracts
│   ├── modeling/                   ← Phase Predictor: LSTM, Transformer, GNN, Pathway, UQ
│   ├── simulator/                  ← Neural ODE/SDE dynamics + attractor analysis
│   ├── rl/                         ← PPO agent, Gymnasium env, reward shaper
│   ├── omics/                      ← Multi-modal VAE, MOFA+ integrator
│   ├── pipeline/                   ← GEO downloader, preprocessor, feature store
│   └── run_pipeline.py             ← Integration: Phase Predict → RL → Recovery
│
├── prototypes/                     ← Runnable toy demos (lightweight deps only)
│   ├── phase_predictor_toy.py      ← RF classifier — 95.4% accuracy ✓
│   ├── phase_predictor_keras_lstm.py ← TF/Keras LSTM prototype
│   ├── antithesis_rl_toy.py        ← Q-learning on discrete cell simulator ✓
│   └── run_prototypes.py           ← Runs both prototypes sequentially
│
├── experiments/
│   ├── experimental_design.md      ← Datasets, baselines, metrics
│   ├── run_experiment.py           ← MLflow-backed experiment runner
│   └── ablation_plan.yaml          ← 10 ablation conditions with hypotheses
│
├── modeling/phase_predictor.md     ← LSTM / Transformer / GNN design specs
├── simulator/cellular_simulator.md ← ODE/SDE cellular dynamics theory
├── rl/rl_policy_engine.md          ← PPO + reward function design
├── omics/multiomics_integration.md ← VAE / MOFA+ / pathway fusion specs
├── pseudocode/module_pseudocode.md ← Full pseudocode for all modules
├── ethics/safety_ethics.md         ← Safety, limitations, ethical constraints
└── roadmap/extension_roadmap.md    ← Week-by-week milestones + future directions
```

---

## 🧱 Core Concept

BioSymphony models disease as a **dynamical system** where:
- The **state** is a high-dimensional molecular vector (gene expression, protein abundance, methylation)
- The **dynamics** are governed by learned differential equations (Neural ODE/SDE)
- **Disease** corresponds to pathological attractors in phase space
- **Therapy** = interventions that steer the system toward healthy equilibria

### Two-Module Architecture

| Module | Role | Status |
|---|---|---|
| **Phase Predictor** (Step 1) | Predict disease phase from molecular time-series | Toy: 95.4% ✓ |
| **Antithesis Engine** (Step 2) | Discover intervention sequences via RL | Toy: converges ✓ |

---

## 📊 Validated Results

### Phase Predictor (Toy — RandomForest on synthetic)
| Phase | Precision | Recall | F1 |
|---|---|---|---|
| Incubation | 1.00 | 1.00 | 1.00 |
| Escalation | 0.89 | 0.93 | 0.91 |
| Plateau | 0.95 | 0.92 | 0.93 |
| Decline | 0.98 | 0.97 | 0.97 |
| **Overall** | **0.96** | **0.95** | **0.95** |

### Integration Pipeline (Toy)
- Phase correctly predicted → mapped to cell state `(1,2,4)`
- RL agent recovered to healthy `(0,0,0)` in **7 steps**
- Actions: antioxidant → silence_mutant → antioxidant → 4× anti_inflammatory

---

## 🔬 Dependencies

- Python ≥ 3.10
- PyTorch ≥ 2.0, torchdiffeq
- PyTorch Geometric (GATv2)
- Stable-Baselines3, gymnasium
- scikit-learn, scipy, numpy, pandas
- scanpy, anndata, GEOparse
- FastAPI, Pydantic, MLflow
- matplotlib, seaborn

See `requirements.txt` or `pyproject.toml` for full pinned list.

---

## 📚 Documentation

| Document | Contents |
|---|---|
| `docs/overview.md` | Scientific motivation, Waddington landscape, module architecture |
| `docs/glossary.md` | 30+ definitions (biological, ML, tools) |
| `docs/research_report.md` | Master ~5000-word research document |
| `architecture/data_flow.md` | End-to-end data flow with ASCII diagrams |
| `roadmap/extension_roadmap.md` | Phases A–F milestones + future directions |
| `experiments/experimental_design.md` | Datasets, baselines, ablation plans |

---

## 📄 License

Research use only. See `ethics/safety_ethics.md` for full terms and limitations.
