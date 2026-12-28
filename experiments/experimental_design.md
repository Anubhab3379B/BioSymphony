# Experimental Design & Evaluation Framework

**Module**: `biosymphony-experiments`  
**Version**: 2.0.0-alpha

---

## 1. Research Objectives (Testable)

| Objective | Hypothesis | Falsification Criterion |
|---|---|---|
| O1: Phase Predictor accuracy | LSTM/Transformer predicts next latent state better than linear baseline | Lower MSE on held-out test set |
| O2: GNN adds signal | Gene interaction graph improves prediction accuracy | Ablation: model without GNN has higher MSE |
| O3: Simulator fidelity | Simulated trajectories statistically resemble observed biological trajectories | MMD distance < threshold |
| O4: RL convergence | PPO agent converges to non-trivial policy | Reward exceeds random baseline by > 2σ |
| O5: Multi-omics benefit | Joint omics integration outperforms single-modality | AUC improvement on held-out evaluation task |

---

## 2. Benchmark Datasets

### Primary: TCGA Pan-Cancer Atlas
```yaml
source: TCGA (GDC portal)
accessions:
  - TCGA-BRCA   # Breast cancer
  - TCGA-LUAD   # Lung adenocarcinoma
  - TCGA-COAD   # Colon adenocarcinoma
  - TCGA-GBM    # Glioblastoma
data_types:
  - RNA-seq (STAR counts)
  - somatic mutations (VCF)
  - methylation (Illumina 450K)
  - clinical metadata
samples_per_cohort: 300–1200
notes: >
  ASSUMPTION: TCGA samples represent disease states at a single time point.
  Pseudo-time ordering (e.g., via Monocle3 or diffusion pseudotime) used
  to approximate trajectories. This is a methodological approximation.
```

### Secondary: GEO Time-Series (Ground Truth Trajectories)
```yaml
# These provide actual longitudinal data for trajectory modeling

GSE48684:  # DNA methylation dynamics, colon cancer
GSE75688:  # Breast cancer single-cell RNA-seq (Chung et al. 2017)
GSE131907: # Lung cancer scRNA-seq (Kim et al. 2020)
E-MTAB-6819: # Intestinal organoid differentiation (ArrayExpress)
```

### Validation: Independent Cohorts
```yaml
# For external validation of generalizability

METABRIC: # Breast cancer genomics + clinical (via ICGC)
GEO-GSE96058: # Breast cancer RNA-seq, n=3207, independent platform
```

---

## 3. Baselines

| Baseline | Description | Justification |
|---|---|---|
| **Linear Autoregression** | VAR(p) model on latent states | Simple temporal baseline |
| **PCA + kNN** | PCA reduction + k-nearest neighbor trajectory | Classical dimensionality reduction |
| **Vanilla LSTM** | LSTM without attention or GNN | Ablation: attention contribution |
| **MOFA+ only** | Integration without deep learning | Compare to VAE approach |
| **Random Policy** | RL: random action selection | Lower bound for RL agent |
| **Human Expert** | Clinical knowledge-based intervention ordering | Upper bound approximation |
| **PRESCIENT** | Published OT-based trajectory inference | State-of-art comparison |
| **scVelo** | RNA velocity–based trajectory model | State-of-art comparison |

> [!NOTE]
> All baselines use identical data splits and preprocessing. Hyperparameters for baselines are tuned on validation set using the same budget as BioSymphony components.

---

## 4. Evaluation Metrics

### Phase Predictor
| Metric | Formula | Notes |
|---|---|---|
| MSE | Mean squared error on latent state | Primary metric |
| Cosine similarity | cos(ŝ, s) | Direction of trajectory |
| Kendall's τ | Rank correlation of gene ordering | Gene-level trajectory |
| AUROC | Classification: disease vs. healthy | If labeled data available |

### Cellular Simulator
| Metric | Notes |
|---|---|
| Maximum Mean Discrepancy (MMD) | Statistical distance between simulated and observed trajectory distributions |
| Energy distance | Alternative distributional distance metric |
| Attractor recovery rate | % of known stable states correctly identified |
| KS test (per-dimension) | Marginal distribution comparison |

### RL Agent
| Metric | Notes |
|---|---|
| Episode return (mean ± std) | Primary convergence measure |
| Convergence rate | Steps until 90% of mean terminal reward |
| Policy entropy | Exploration diversity |
| Intervention sparsity | Mean L1 norm of actions |
| Healthy attractor proximity | Distance to reference at episode end |

### Multi-Omics Integration
| Metric | Notes |
|---|---|
| Reconstruction MSE (per modality) | VAE quality |
| KL divergence | Latent space regularity |
| Factor-phenotype correlation (MOFA+) | Biological interpretability |
| Downstream task accuracy | Survival prediction, subtype classification |

---

## 5. Ablation Studies

```yaml
# experiments/ablation_plan.yaml

ablations:
  - name: "No_GNN"
    description: "Remove gene interaction GNN; use MLP for gene features"
    target_metric: "phase_predictor_mse"

  - name: "No_Attention"
    description: "Replace attention in LSTM with last-hidden-state only"
    target_metric: "phase_predictor_mse"

  - name: "Single_Omics_Transcriptomics"
    description: "Use only RNA-seq; disable proteomics/methylation encoders"
    target_metric: "downstream_auroc"

  - name: "No_Pathway_Aggregation"
    description: "Remove pathway aggregation layer; use raw gene embeddings"
    target_metric: "phase_predictor_mse"

  - name: "ODE_Only_No_SDE"
    description: "Replace SDE simulator with deterministic ODE"
    target_metric: "simulator_mmd"

  - name: "No_Reward_Sparsity"
    description: "Remove intervention sparsity component from reward"
    target_metric: "rl_action_l1_norm"

  - name: "No_Reward_Smoothness"
    description: "Remove smoothness penalty from reward"
    target_metric: "rl_trajectory_smoothness"

  - name: "Transformer_vs_LSTM"
    description: "Compare Transformer and LSTM architectures directly"
    target_metric: "phase_predictor_mse"
```

---

## 6. Robustness & Sensitivity Tests

```
Test 1: Dataset Size Sensitivity
  → Train on {10%, 25%, 50%, 100%} of data
  → Report: learning curve and metric degradation

Test 2: Noise Injection
  → Add Gaussian noise ε ~ N(0, σ²) to inputs
  → Vary σ ∈ {0.01, 0.05, 0.1, 0.2}
  → Report: metric degradation vs. σ

Test 3: Missing Modality Robustness
  → Evaluate multi-omics model with 1, 2, or 3 modalities available
  → Report: performance vs. modality count

Test 4: Out-of-Distribution Generalization
  → Train on TCGA-BRCA, evaluate on GEO-GSE96058 (different platform)
  → Report: MSE degradation, cross-dataset calibration

Test 5: Hyperparameter Sensitivity
  → Random search over hyperparameter space (100 trials)
  → Report: metric variance across hyperparameter configurations
```

---

## 7. Experimental Tracking Setup

```python
# experiments/run_experiment.py

import mlflow
import mlflow.pytorch
import hashlib
import json

def run_experiment(config: dict, model, train_fn, eval_fn):
    """
    Standardized experiment runner with full provenance tracking.
    """
    config_hash = hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()

    mlflow.set_experiment("biosymphony_v2")
    with mlflow.start_run(run_name=f"{config['name']}_{config_hash[:8]}"):
        mlflow.log_params(config)
        mlflow.log_param("git_hash", get_git_hash())
        mlflow.log_param("data_hash", config["data_hash"])  # DVC hash

        train_fn(model, config)
        metrics = eval_fn(model, config)

        mlflow.log_metrics(metrics)
        mlflow.pytorch.log_model(model, "model")

        # Log assumptions
        mlflow.log_text(
            "\n".join(config.get("assumptions", [])),
            "assumptions.txt"
        )
    return metrics
```

---

## 8. Publication-Ready Reporting Plan

| Figure | Content | Tool |
|---|---|---|
| Fig 1 | System architecture diagram | Draw.io / Inkscape |
| Fig 2 | Phase predictor MSE vs. baseline | Seaborn + matplotlib |
| Fig 3 | UMAP of latent space colored by phenotype | scanpy + matplotlib |
| Fig 4 | Simulated vs. observed trajectories | Plotly (3D) |
| Fig 5 | RL learning curves (reward, entropy) | W&B panels |
| Fig 6 | Ablation study heatmap | Seaborn |
| Fig 7 | Policy interpretation (intervention weights) | SHAP + bar plots |
| Supp. | Robustness tests, sensitivity analyses | matplotlib |
