# BioSymphony (Expanded Edition)
## A Dynamical Systems Framework for AI-Driven Genetic Phase Modeling and Reinforcement-Based Cellular Stabilization

**Version**: 2.1.0-alpha | **Author**: Anubhab Chakraborty | **Submission**: MSc Biotechnology Thesis Iteration

---

## Abstract

The increasing availability of genomic data and advances in artificial intelligence have transformed biomedical research, particularly in precision oncology. However, most existing machine learning applications in healthcare focus on classification tasks, such as disease detection or treatment outcome prediction. These approaches typically treat diseases as static states rather than dynamic biological processes that evolve over time. In reality, diseases such as cancer emerge from complex nonlinear interactions within molecular regulatory networks and progress through multiple phases characterized by distinct genetic and cellular states.

This research proposes **BioSymphony**, a computational framework that models disease progression as a dynamical system evolving within molecular phase space. Rather than directly predicting therapeutic interventions, the proposed framework identifies disease progression phases and explores stabilizing intervention trajectories through reinforcement learning within a simulated cellular environment. The central hypothesis of this work is that pathological processes can be interpreted as trajectories that move biological systems away from stable attractor states representing healthy cellular function. By identifying these trajectories and computationally exploring counter-trajectories that restore stability, artificial intelligence systems may generate hypotheses for personalized therapeutic strategies.

---

## 1. Introduction

BioSymphony is a unified, interdisciplinary computational biotechnology platform designed to model disease progression as a dynamical system and discover restorative interventions through reinforcement learning. The project bridges computer science, machine learning, systems biology, genomics, and regenerative medicine into a single coherent research framework.

**Core Insight**: Diseases evolving at the molecular level progress through distinct phases driven by underlying gene regulatory cascades. If these phases can be accurately identified from time-series molecular data, reinforcement learning can be used to discover intervention sequences that steer the cellular system back toward a healthy equilibrium.

---

## 2. Literature Review (Expanded)

### 2.1 Artificial Intelligence in Precision Medicine

Artificial intelligence has rapidly transformed biomedical research by enabling the analysis of large and complex datasets. Machine learning techniques have been widely used to analyze genomic data, identify disease biomarkers, and predict treatment responses. Deep learning models such as convolutional neural networks and recurrent neural networks have demonstrated remarkable success in image-based diagnostics and sequential data analysis.

### 2.2 Disease as a Dynamical System

From a systems biology perspective, cellular processes can be modeled as nonlinear dynamical systems:

$$\frac{dx}{dt} = f(x, \theta)$$

where $x(t)$ represents the molecular state (e.g., gene expression levels) and $\theta$ captures genetic and environmental parameters. BioSymphony builds upon the Waddington landscape analogy, where health is a stable attractor basin and disease is a escape from that basin into pathological attractors.

### 2.3 Reinforcement Learning in Healthcare

Reinforcement learning (RL) has been applied to treatment planning, drug dosage optimization, and sequential decision-making. However, few systems model biological stabilization explicitly as a control problem where the agent learns to steer the system back toward a target manifold.

---

## 4. Proposed Methodology (Expanded)

### 4.1 Genetic Phase Predictor

We define the state $x(t) \in \mathbb{R}^n$. The system learns a mapping:

$$P(x_{t-k:t}) \rightarrow \text{Phase}$$

using a **Temporal Graph Neural Network (TemporalGNN)**. The architecture incorporates:
1. **Spatial Aggregation**: GATv2Conv layers capture regulatory network dependencies $G=(V, E)$.
2. **Temporal Integration**: LSTM gated units process sequences of graph embeddings to identify phase-specific dynamics.

### 4.2 Antithesis Reinforcement Engine

The recovery process is modeled as a Markov Decision Process (MDP):
- **State**: Latent molecular representation $z \in \mathbb{R}^d$.
- **Action**: Intervention classes (e.g., `boost_chaperone`, `antioxidant`).
- **Reward Function**: 
  $$R = \begin{cases} +10 & \text{if healthy\_state} \\ -(\sum \text{stressors}) \times 0.2 - 1 & \text{otherwise} \end{cases}$$

---

## 5. Results and Discussion (Narrative)

Preliminary experiments conducted on synthetic biological datasets demonstrate that temporal deep learning models can successfully identify phase transitions within simulated molecular signals. Furthermore, reinforcement learning agents operating within simplified cellular state simulations learned intervention strategies that reduce pathological indicators such as oxidative stress and protein misfolding. These findings suggest that disease stabilization can be conceptualized as a computational control problem within biological dynamical systems.

Future work will focus on:
- Integrating real multi-omics datasets (RNA-seq + Methylation)
- Meta-learning approaches for inter-patient variability
- Hierarchical control for multi-organ pathway synchronization

---

## 6. Mathematical Grounding

### 6.1 GNN-ODE Formulation

BioSymphony models the transformation of molecular state through graph-informed differential equations:

$$\frac{dh}{dt} = \text{GNN}(h(t), G, A(t))$$

where $h(t)$ is the hidden state of the nodes in the regulatory graph $G$, and $A(t)$ represents external intervention actions.

### 6.2 Convergence Metrics

Optimal policies are evaluated via the cumulative return:

$$G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}$$

Where $\gamma = 0.99$ to prioritize long-term cellular stability over immediate expression changes.

---

## 6. Dataset Strategy

### 6.1 Primary Dataset

**GSE212041** — Longitudinal neutrophil RNA-seq from hospitalised COVID-19 patients
- Timepoints: Day 0, 3, 7
- Useful for: temporal expression changes during disease course
- Preprocessor: `src/pipeline/preprocess_geo.py`

### 6.2 Secondary Candidates

| Accession | Disease | Timepoints | Use |
|---|---|---|---|
| GSE75688 | Breast cancer (scRNA-seq) | Cross-sectional | VAE training |
| GSE131907 | Lung cancer (scRNA-seq) | Cross-sectional | Multi-omics |
| GSE171012 | Psoriasis | Treatment response | Intervention dynamics |
| GSE112366 | Crohn's disease | Integrative | Multi-omics integration |

### 6.3 Reference Databases

| Database | Use in BioSymphony |
|---|---|
| STRING DB | Gene interaction graph edges |
| MSigDB (Hallmarks) | Pathway membership masks |
| Reactome | Curated biological pathways |
| GTEx | Healthy tissue reference |
| JASPAR | Transcription factor binding |

---

## 7. Integration Pipeline

The end-to-end pipeline connects all modules:

1.  **Input**: Gene expression time-series (or synthetic features)
2.  **Phase Predictor**: Classifies current phase + confidence score
3.  **State Mapping**: Phase → initial cellular simulator state
4.  **RL Agent**: Computes optimal intervention sequence
5.  **Simulator**: Executes intervention trajectory
6.  **Output**: Recovery plot + JSON report + biological interpretation

Pipeline runner: `src/run_pipeline.py`
Output: `results/pipeline_{id}_report.json` + `figs/pipeline_{id}_recovery.png`

---

## 8. Experimental Design

### 8.1 Ablation Studies (10 planned)

1.  No GNN (replace with MLP)
2.  No temporal attention (last hidden state only)
3.  Single omics only (transcriptomics)
4.  No pathway aggregation
5.  ODE only (no SDE noise)
6.  No reward sparsity penalty
7.  No reward smoothness penalty
8.  Transformer vs LSTM (direct comparison)
9.  Time-delta PE vs index PE
10. β-VAE (β=1 vs β=4)

### 8.2 Evaluation Metrics

| Module | Metric |
|---|---|
| Phase Predictor | MSE, phase accuracy, calibration (ECE) |
| Simulator | MMD distance to real trajectories |
| RL Agent | Convergence rate, intervention sparsity, cumulative reward |
| VAE | ELBO, reconstruction MSE, downstream AUROC |

---

## 9. Key Hypotheses

| ID | Hypothesis | Validation Method |
|---|---|---|
| H1 | Pathway-level aggregated features improve generalisation | Ablation 4 |
| H2 | Protein-level features (AlphaFold instability scores) improve early escalation detection | Future: add node features to GNN |
| H3 | Derivative features from pre-training transfer across diseases | Future: transfer learning study |
| H4 | GNN adds predictive signal beyond per-gene features | Ablation 1 |
| H5 | SDE stochasticity captures real biological noise better than deterministic ODE | Ablation 5 |
| H6 | RL trained in simulation approximates plausible biological heuristics | Compare policy actions to known drug classes |

---

## 10. Scientific Caveats

> [!CAUTION]
> All outputs are computational hypotheses. No clinical decisions should ever be based on BioSymphony outputs without rigorous experimental validation.

1.  **Pseudotime ≠ real time**: TCGA/GEO cross-sectional data uses pseudotime approximation
2.  **Simulator gap**: Neural ODE/SDE captures qualitative, not mechanistic, dynamics
3.  **Latent space interpretation**: VAE decoder + SHAP provides approximate gene-level mapping
4.  **RL policies ≠ therapies**: Discovered policies are ranked hypotheses, not treatment recommendations
5.  **Data representativeness**: Models trained on COVID-19/cancer data may not generalise to other diseases

---

## 11. File Structure

```
BioSymphony/
├── pyproject.toml              # uv-managed dependencies
├── requirements.txt            # pip fallback
├── Dockerfile                  # Multi-stage uv build
├── config/                     # YAML configurations
│   ├── predictor_config.yaml
│   ├── rl_config.yaml
│   └── pipeline_config.yaml
├── docs/                       # Documentation
│   ├── overview.md
│   └── glossary.md
├── architecture/               # Architecture docs
│   ├── system_architecture.md
│   └── data_flow.md
├── roadmap/
│   └── extension_roadmap.md
├── src/                        # Python source modules
│   ├── biosymphony/            # Schemas
│   ├── modeling/               # Phase Predictor models
│   ├── simulator/              # Neural ODE/SDE
│   ├── rl/                     # PPO, reward, env
│   ├── omics/                  # VAE, MOFA+
│   ├── pipeline/               # GEO ingestion, feature store
│   └── run_pipeline.py         # Integration pipeline runner
├── prototypes/                 # Runnable toy demos
│   ├── phase_predictor_toy.py
│   ├── phase_predictor_keras_lstm.py
│   ├── antithesis_rl_toy.py
│   └── run_prototypes.py
├── experiments/
│   ├── run_experiment.py       # MLflow experiment runner
│   └── ablation_plan.yaml
├── models/                     # Saved model weights (gitignored)
├── results/                    # Experiment outputs (gitignored)
├── figs/                       # Generated figures (gitignored)
└── data/                       # Downloaded datasets (gitignored)
```

---

## 12. References

1.  Waddington, C.H. (1957). *The Strategy of the Genes*
2.  Chen, R.T.Q. et al. (2018). Neural Ordinary Differential Equations. NeurIPS
3.  Schulman, J. et al. (2017). Proximal Policy Optimization. arXiv:1707.06347
4.  Argelaguet, R. et al. (2020). MOFA+. *Genome Biology*
5.  Brody, S. et al. (2021). How Attentive are Graph Attention Networks? ICLR
6.  Lakshminarayanan, B. et al. (2017). Simple and Scalable Uncertainty. NeurIPS
7.  Sutton, R.S. & Barto, A.G. (2018). Reinforcement Learning (2nd ed.)
8.  Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS
9.  Kingma, D.P. & Welling, M. (2013). Auto-Encoding Variational Bayes. ICLR
10. Strogatz, S.H. (2015). Nonlinear Dynamics and Chaos (2nd ed.)
