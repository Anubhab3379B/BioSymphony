# BioSymphony v2.0 — Scientific Overview

> **Research use only.** All outputs are computational hypotheses requiring experimental validation.

---

## 1. Core Scientific Concept

BioSymphony models disease as a **dynamical system evolving through molecular phase space**. Each cell's biological state — its gene expression levels, protein abundance, and epigenetic marks — is represented as a single point in a high-dimensional space. As time progresses, this point traces a **trajectory** through that space.

### What is Phase Space?

Imagine a coordinate system where every axis represents a different molecule (gene, protein, or metabolite). A cell "lives" at a certain point in this space at any given moment. As the cell responds to signals, damage, or disease, it moves — the trajectory of that movement tells us the story of how disease progresses.

**Healthy cells** occupy a "valley" (attractor basin) in this landscape — they resist small perturbations and return to normal.

**Diseased cells** have been pushed into a different valley — a **pathological attractor** — and resist returning to health without intervention.

---

## 2. The Waddington Landscape Analogy

Conrad Waddington (1957) described cell differentiation as a ball rolling down a landscape of hills and valleys (the "epigenetic landscape"). BioSymphony applies this concept computationally:

| Biological Concept | Mathematical Equivalent |
|---|---|
| Healthy cell state | Stable equilibrium (fixed point with all negative eigenvalues) |
| Disease state | Pathological attractor in molecular phase space |
| Disease progression | Trajectory from healthy basin toward disease basin |
| Therapy | Intervention that perturbs the system back toward healthy attractor |

---

## 3. Why Gene Expression Time-Series?

Gene expression captures **which genes are turned on or off** at a given moment. Longitudinal (time-series) measurements reveal **how the pattern changes** — the direction and speed of movement through molecular space.

Key biological facts that motivate this approach:
- Gene regulatory cascades have characteristic time delays (transcription factor → mRNA → protein: minutes to hours)
- Different disease phases (incubation, escalation, plateau, decline) produce characteristic expression signatures
- Temporal patterns contain more information than a single snapshot

---

## 4. Two-Module Architecture

### Module 1: Genetic Disease Phase Predictor (Step 1)

**Goal**: Given a recent window of molecular states, predict the next state and classify the current disease phase.

- Input: A latent molecular state sequence `[s_{t-k}, ..., s_t]` of length `k`
- Output: Predicted next state `s_{t+1}` + uncertainty estimate
- Architecture options: LSTM with temporal attention, or Transformer with time-delta positional encoding
- Augmented by a Gene Interaction Graph Neural Network (GATv2) that captures gene regulatory structure

### Module 2: Antithesis Reinforcement Engine (Step 2)

**Goal**: Discover intervention sequences that steer a simulated diseased cell toward a healthy equilibrium.

- Formulated as an MDP (Markov Decision Process)
- State: latent molecular vector `s ∈ ℝ^128`
- Actions: continuous intervention vectors that perturb the drift function
- Agent: PPO Actor-Critic (Proximal Policy Optimization)
- Reward: biologically motivated — reward proximity to healthy reference, penalise abrupt transitions and unnecessarily large interventions

---

## 5. How the Modules Connect

```
Gene Expression Data (Time-Series)
        │
        ▼
Multi-Omics VAE + MOFA+
  → Compress to latent space [D=128]
        │
        ├──► Phase Predictor (LSTM/Transformer + GNN)
        │      → Current phase label
        │      → Predicted next state
        │      → Uncertainty score
        │
        └──► Cellular Simulator (Neural ODE/SDE)
               → Simulates cellular dynamics
                      │
                      ▼
               RL Policy Engine (PPO)
               → Proposes interventions
               → Evaluated in simulation
                      │
                      ▼
               Output & Interpretation
               → Intervention ranking
               → Biological analog mapping (SHAP)
               → Confidence + validation flags
```

---

## 6. Data Sources

| Source | URL | Use in BioSymphony |
|---|---|---|
| GEO (Gene Expression Omnibus) | https://www.ncbi.nlm.nih.gov/geo/ | Time-series expression datasets |
| TCGA (The Cancer Genome Atlas) | https://portal.gdc.cancer.gov/ | Pan-cancer multi-omics snapshots |
| GTEx | https://gtexportal.org | Normal tissue expression reference |
| STRING DB | https://string-db.org | Protein-protein interaction network |
| MSigDB | https://www.gsea-msigdb.org | Gene set / pathway membership |
| Reactome | https://reactome.org | Curated biological pathways |
| JASPAR | https://jaspar.elixir.no | Transcription factor binding motifs |

---

## 7. Scientific Caveats (Important)

> [!CAUTION]
> BioSymphony is a **computational research tool**, not a clinical decision system.

1. **Pseudotime approximation**: TCGA data is cross-sectional (one time-point per patient). Pseudotime ordering (Monocle3, Diffusion Pseudotime) is used to approximate longitudinal dynamics — this is a methodological approximation, not actual time resolution.

2. **Simulator gap**: The Neural ODE/SDE simulator learns dynamics from data. It does not model biochemical reactions at a mechanistic level. Qualitative dynamics are captured, not exact kinetics.

3. **Latent space interpretation**: Mapping latent dimensions back to specific genes or pathways (via VAE decoder + SHAP) is an approximation. All biological interpretations carry "confidence: LOW — requires experimental validation."

4. **RL policies ≠ therapies**: Policies discovered in simulation provide a ranked hypothesis space. They must be validated experimentally before any wet-lab or clinical consideration.

---

## 8. Key References

- Waddington, C.H. (1957). The Strategy of the Genes.
- Chen, R.T.Q. et al. (2018). Neural Ordinary Differential Equations. NeurIPS.
- Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Argelaguet, R. et al. (2020). MOFA+: a statistical framework for comprehensive integration of multi-modal single-cell data. *Genome Biology*.
- Brandes, N. et al. (2022). Genome-wide prediction of disease variants. NeurIPS (GeneFormer).
- Szklarczyk, D. et al. (2021). STRING v11.5. *Nucleic Acids Research*.
- Sutton, R.S. & Barto, A.G. (2018). Reinforcement Learning: An Introduction (2nd ed.).
