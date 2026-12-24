# BioSymphony: System Architecture Reference

**Version**: 2.0.0-alpha | **Status**: Research Prototype | **Date**: 2026-03-17

---

## 1. Core Design Philosophy

BioSymphony treats disease as a **dynamical system evolving in molecular phase space**. Each molecular state is a point in a high-dimensional space; trajectories through this space represent cellular evolution over time. The system's goal is to learn policies that steer aberrant trajectories back toward healthy attractor basins.

### Design Principles
| Principle | Mechanism |
|---|---|
| Scientific rigor | All biological claims cite literature; assumptions are labeled |
| Modularity | Each module is independently testable and swappable |
| Reproducibility | Deterministic seeds, DVC data versioning, MLflow experiment tracking |
| Extensibility | Plugin hooks for new omics layers and RL algorithms |
| Transparency | Attention maps, SHAP values, explicit assumption logging |

---

## 2. Module Map

```
┌─────────────────────────────────────────────────────────────────┐
│                    BioSymphony v2.0 System                      │
├────────────────────────┬────────────────────────────────────────┤
│   DATA LAYER           │   INTELLIGENCE LAYER                   │
│                        │                                        │
│  ┌──────────────────┐  │  ┌──────────────┐ ┌─────────────────┐ │
│  │ Genomics Pipeline│  │  │Phase Predictor│ │  GNN (Gene Int.)│ │
│  │ FASTQ→ExprMatrix │  │  │ LSTM/Transf. │ │  PyTorch Geom.  │ │
│  └────────┬─────────┘  │  └──────┬───────┘ └────────┬────────┘ │
│           │            │         │                   │          │
│  ┌────────▼─────────┐  │         └─────────┬─────────┘          │
│  │ Multi-Omics Int. │  │                   ▼                    │
│  │ VAE + MOFA+      │──┼──────►  ┌─────────────────┐           │
│  └──────────────────┘  │         │ Cellular Simulator│          │
│                        │         │   ODE / SDE       │          │
│   INFRASTRUCTURE       │         └────────┬──────────┘          │
│                        │                  │                     │
│  ┌──────────────────┐  │         ┌────────▼──────────┐          │
│  │ MLflow / W&B     │  │         │  RL Policy Engine │          │
│  │ DVC + Git        │  │         │  PPO Actor-Critic  │          │
│  │ Snakemake/Docker │  │         └────────┬──────────┘          │
│  └──────────────────┘  │                  │                     │
│                        │         ┌────────▼──────────┐          │
│                        │         │  Output & Viz     │          │
│                        │         │  FastAPI Gateway   │          │
│                        │         └───────────────────┘          │
└────────────────────────┴────────────────────────────────────────┘
```

---

## 3. Module API Contracts

### 3.1 `biosymphony-data` — Data Ingestion & Pipeline

**Responsibility**: Raw biological data → normalized feature matrix.

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/pipeline/submit` | POST | `{ source: "GEO", accession: "GSExxxx" }` | `{ run_id }` |
| `/pipeline/{run_id}/status` | GET | — | `{ status, progress, logs }` |
| `/feature-store/query` | POST | `{ sample_ids[], gene_ids[] }` | `OmicsMatrix` |
| `/feature-store/version` | GET | — | `{ hash, date, normalization }` |

### 3.2 `biosymphony-omics` — Multi-Omics Integration

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/omics/integrate` | POST | `{ modalities: [OmicsMatrix] }` | `{ embedding_id }` |
| `/omics/{embedding_id}` | GET | — | `{ latent_vector, weights }` |
| `/pathway/aggregate` | POST | `{ latent_vector, pathway_db: "MSigDB" }` | `{ pathway_scores }` |
| `/graph/neighborhood` | GET | `{ gene_id, k: 2 }` | `{ neighbors, edges }` |

### 3.3 `biosymphony-predictor` — Phase Predictor

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/predict/phase` | POST | `{ sequence: [latent[t-k..t]], model: "transformer" }` | `PhasePrediction` |
| `/predict/trajectory` | POST | `{ initial_state, horizon: T }` | `{ trajectory[T] }` |
| `/model/uncertainty` | POST | `{ input }` | `{ mean, variance, samples }` |

### 3.4 `biosymphony-simulator` — Cellular Simulator

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/simulate/trajectory` | POST | `{ initial_state, t_span, method: "RK45" }` | `SimulationResult` |
| `/simulate/perturb` | POST | `{ state, intervention }` | `SimulationResult` |
| `/equilibrium/detect` | POST | `{ trajectory }` | `{ stable_states[], lyapunov[] }` |
| `/attractor/landscape` | GET | `{ state_range }` | `{ energy_grid }` |

### 3.5 `biosymphony-rl` — RL Policy Engine

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/agent/train` | POST | `{ config: RLConfig }` | `{ experiment_id }` |
| `/agent/{id}/metrics` | GET | — | `{ reward_curve, entropy, kl_div }` |
| `/policy/evaluate` | POST | `{ policy_id, initial_state }` | `RLTrajectory` |
| `/policy/top-k` | GET | `{ k: 5 }` | `{ policies[], interpretations[] }` |

---

## 4. Shared Data Schemas (Pydantic)

```python
# biosymphony/schemas.py

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Literal

class OmicsMatrix(BaseModel):
    sample_ids: List[str]
    gene_ids: List[str]
    values: List[List[float]]       # shape: [n_samples, n_genes]
    modality: Literal["transcriptomics", "genomics", "proteomics", "methylation"]
    normalization: str              # e.g., "DESeq2_VST", "quantile", "TMM"
    metadata: Dict[str, str]        # organism, tissue, condition, source_db

class PhasePrediction(BaseModel):
    predicted_state: List[float]    # latent vector of dim D
    uncertainty: float              # epistemic uncertainty (MCDropout variance)
    model_version: str
    attention_weights: Optional[List[float]] = None  # interpretability

class SimulationResult(BaseModel):
    states: List[List[float]]       # shape: [T, D]
    time_points: List[float]        # shape: [T]
    stable: bool
    lyapunov_exponent: Optional[float] = None
    converged_to: Optional[List[float]] = None  # attractor state

class RLTrajectory(BaseModel):
    interventions: List[Dict]       # sequence of actions
    cumulative_reward: float
    final_state: List[float]
    convergence_step: Optional[int] = None
    converged: bool

class PolicyInterpretation(BaseModel):
    action: str                    # e.g., "reduce dimension 14 by 0.3"
    biological_analog: str         # e.g., "possible MAPK inhibition signal"
    confidence: float
    assumption: str                # EXPLICIT: "assumes latent dim 14 ~ ERK activity"
    validation_required: bool = True  # always True
```

---

## 5. Infrastructure Tiers

### Tier 1: Single Workstation (Development)
```yaml
orchestration: Snakemake (local)
compute: GPU workstation (RTX 3090+)
storage: Local SSD + external NAS
tracking: MLflow (local server)
containers: Docker Desktop
data_version: DVC (local remote)
```

### Tier 2: HPC Cluster (Research Scale)
```yaml
orchestration: Snakemake + SLURM profile
compute: A100 nodes (multi-GPU)
storage: Lustre / GPFS parallel filesystem
tracking: MLflow (shared server)
containers: Singularity (HPC-compatible)
data_version: DVC (remote: S3 or HDFS)
```

### Tier 3: Cloud (Collaborative / Large-Scale)
```yaml
orchestration: Nextflow / CWL on AWS Batch
compute: AWS Batch (spot instances), GCP Life Sciences
storage: S3 / GCS (versioned buckets, lifecycle policies)
tracking: Weights & Biases cloud
containers: Docker → ECR / GCR
secrets: AWS Secrets Manager / GCP Secret Manager
data_version: DVC (S3 remote)
```

---

## 6. Reproducibility Guarantees

1. **Data**: DVC-tracked with SHA256 hash for all input files
2. **Code**: Git-tagged releases for each experiment
3. **Environment**: Docker image pinned by digest (not just tag)
4. **Random state**: All seeds recorded in experiment config (`seed: 42` default)
5. **Model training**: Deterministic training via `torch.use_deterministic_algorithms(True)`
6. **Pipeline runs**: Snakemake DAG captures full provenance graph
