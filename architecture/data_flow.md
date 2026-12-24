# BioSymphony: End-to-End Data Flow

**Version**: 2.0.0-alpha | **Module**: `biosymphony-architecture`

---

## Data Flow Overview

```
╔══════════════════════════════════════════════════════════════════════════╗
║                    BIOSYMPHONY v2.0 DATA FLOW                           ║
╠══════════════════════════════════════╦═══════════════════════════════════╣
║   DATA INGESTION LAYER               ║   MODEL / INTELLIGENCE LAYER     ║
╠══════════════════════════════════════╩═══════════════════════════════════╣
║                                                                          ║
║  ┌─────────────┐  ┌─────────────┐  ┌──────────────────────────────────┐ ║
║  │  GEO API    │  │  TCGA/GDC   │  │  Raw FASTQ Files (local)         │ ║
║  │  GEOparse   │  │  TCGAbiolinks│  │  (bulk RNA-seq / WGS / WES)      │ ║
║  └──────┬──────┘  └──────┬──────┘  └─────────────┬────────────────────┘ ║
║         └────────────────┼────────────────────────┘                     ║
║                          │                                               ║
║                          ▼                                               ║
║         ┌────────────────────────────────────┐                           ║
║         │        GENOMICS PIPELINE           │  (Snakemake DAG)          ║
║         │  FastQC → TrimGalore → STAR /BWA   │                           ║
║         │  Salmon / RSEM quantification       │                           ║
║         │  DESeq2 VST normalization           │                           ║
║         │  ComBat-seq batch correction        │                           ║
║         └──────────────────┬─────────────────┘                           ║
║                            ▼                                             ║
║         ┌────────────────────────────────────┐                           ║
║         │         FEATURE STORE              │                           ║
║         │  AnnData (.h5ad) — scanpy compat.  │                           ║
║         │  Parquet files (DVC-versioned)     │                           ║
║         │  Shape: [n_samples × n_genes]      │                           ║
║         └──────────────────┬─────────────────┘                           ║
║                            │                                             ║
╠════════════════════════════╪═════════════════════════════════════════════╣
║   MULTI-OMICS INTEGRATION  │                                             ║
║                            ▼                                             ║
║         ┌────────────────────────────────────┐                           ║
║         │     MULTI-MODAL VAE + MOFA+         │                          ║
║         │  Modalities: RNA-seq / Protein /    │                          ║
║         │              Methylation / ATAC-seq │                          ║
║         │  Product-of-Experts posterior       │                          ║
║         │  → Latent vector z ∈ ℝ^128          │                          ║
║         └────────┬───────────────┬────────────┘                          ║
║                  │               │                                       ║
║       Pathway    │               │   Gene-level features                 ║
║       Aggregation│               │                                       ║
║                  ▼               ▼                                       ║
║         ┌──────────────┐  ┌──────────────────────┐                       ║
║         │   Pathway    │  │  GATv2 Gene          │                       ║
║         │   Scores     │  │  Interaction GNN     │                       ║
║         │ [batch, P]   │  │  (STRING DB edges)   │                       ║
║         └──────┬───────┘  └──────────┬───────────┘                       ║
║                └──────────┬──────────┘                                   ║
║                           │                                              ║
╠═══════════════════════════╪══════════════════════════════════════════════╣
║   PHASE PREDICTOR         │                                              ║
║                           ▼                                              ║
║         ┌────────────────────────────────────┐                           ║
║         │   PHASE PREDICTOR                  │                           ║
║         │   Input: seq [batch, T=8, D=128]   │                           ║
║         │   + GNN embedding                  │                           ║
║         │   + Pathway scores                 │                           ║
║         │                                    │                           ║
║         │   Architecture (configurable):     │                           ║
║         │   ├─ Transformer (time-delta PE)   │                           ║
║         │   └─ LSTM + Multi-Head Attention   │                           ║
║         │                                    │                           ║
║         │   Output:                          │                           ║
║         │   ├─ ŝ_{t+1} [batch, 128]         │ ← next latent state       ║
║         │   └─ uncertainty [batch]           │ ← epistemic uncertainty   ║
║         └────────────────┬───────────────────┘                           ║
║                          │                                               ║
╠══════════════════════════╪═══════════════════════════════════════════════╣
║   CELLULAR SIMULATOR     │                                               ║
║                          ▼                                               ║
║         ┌────────────────────────────────────┐                           ║
║         │   CELLULAR DYNAMICS SIMULATOR       │                          ║
║         │   Neural ODE: ds/dt = f_θ(s, t ,u) │                          ║
║         │      OR                             │                          ║
║         │   SDE: ds = f_θ dt + σ_θ dW        │                          ║
║         │                                    │                           ║
║         │   ← Phase Predictor seeds          │                           ║
║         │     initial state s_0              │                           ║
║         │                                    │                           ║
║         │   AttractorAnalyzer:               │                           ║
║         │   ├─ Fixed point detection         │                           ║
║         │   └─ Lyapunov stability            │                           ║
║         └────────────────┬───────────────────┘                           ║
║                          │                                               ║
╠══════════════════════════╪═══════════════════════════════════════════════╣
║   RL POLICY ENGINE       │                                               ║
║                          ▼                                               ║
║         ┌────────────────────────────────────┐                           ║
║         │   CELLULAR DYNAMICS GYM ENV         │                          ║
║         │   state: s ∈ ℝ^128                  │                          ║
║         │   action: a ∈ [-1,1]^16             │                          ║
║         │   reward: BiologicalRewardShaper    │                          ║
║         └────────────────┬───────────────────┘                           ║
║                          │                                               ║
║                          ▼                                               ║
║         ┌────────────────────────────────────┐                           ║
║         │   PPO ACTOR-CRITIC (SB3)            │                          ║
║         │   Learns π: s → a                  │                          ║
║         │   Objective: max Σ R(s_t, a_t)     │                          ║
║         └────────────────┬───────────────────┘                           ║
║                          │                                               ║
╠══════════════════════════╪═══════════════════════════════════════════════╣
║   OUTPUT & INTERPRETATION│                                               ║
║                          ▼                                               ║
║         ┌────────────────────────────────────┐                           ║
║         │   POLICY INTERPRETATION (SHAP)     │                           ║
║         │   ├─ Action → latent dim mapping   │                           ║
║         │   ├─ Latent dim → gene / pathway   │                           ║
║         │   └─ Confidence + assumption flags │                           ║
║         └────────────────┬───────────────────┘                           ║
║                          │                                               ║
║                          ▼                                               ║
║         ┌────────────────────────────────────┐                           ║
║         │   FastAPI REST GATEWAY             │                           ║
║         │   Pydantic-validated schemas       │                           ║
║         │   MLflow model registry           │                           ║
║         └────────────────────────────────────┘                           ║
╚══════════════════════════════════════════════════════════════════════════╝
```

---

## Data Schema at Each Stage

| Stage | Schema | Shape |
|---|---|---|
| Raw expression matrix | `OmicsMatrix` (Pydantic) | `[n_samples, n_genes]` |
| AnnData feature store | `anndata.AnnData` | `obs=[samples], var=[genes]` |
| Latent state (VAE output) | `torch.Tensor` | `[batch, 128]` |
| Sequence for predictor | `torch.Tensor` | `[batch, T=8, 128]` |
| Phase prediction output | `PhasePrediction` (Pydantic) | `D=128 + uncertainty` |
| Simulator trajectory | `SimulationResult` (Pydantic) | `[T, batch, 128]` |
| RL episode trajectory | `RLTrajectory` (Pydantic) | variable length |
| API response | JSON (FastAPI) | validated by Pydantic |

---

## Data Versioning & Provenance

```
Raw Data (DVC-tracked, SHA256 hashed)
    │
    ├─── Git tag: data-v{X}.{Y}
    │
Processed AnnData (DVC-tracked)
    │
    ├─── pipeline_version: "2.0.0" stored in adata.uns
    ├─── git_hash: stored in adata.uns
    │
Trained Models (MLflow-tracked)
    │
    ├─── run_id, params, metrics, artifacts logged
    ├─── Docker image digest pinned for reproducibility
    └─── torch.use_deterministic_algorithms(True) during training
```
