# Multi-Omics Integration Design

**Module**: `biosymphony-omics`  
**Version**: 2.0.0-alpha

---

## 1. Motivation

Single-omics data captures only one layer of the biological regulatory hierarchy. Integration of multiple omics layers improves:
- Biological completeness (transcription + translation + protein state)
- Robustness to modality-specific noise
- Discovery of cross-modal regulatory relationships

**This module implements two complementary approaches**:
1. **MOFA+** (Model-based sparse factorization) — interpretable, statistically grounded
2. **Multi-modal VAE** — flexible, learnable, scalable to high-dimensional data

---

## 2. Supported Omics Modalities

| Modality | Data Type | Typical Dimensionality |
|---|---|---|
| Transcriptomics (RNA-seq) | Gene expression counts | ~20,000 genes |
| Genomics (WES/WGS) | Somatic variant matrix | ~500K–1M positions |
| Proteomics (MS-based) | Protein abundance | ~10,000 proteins |
| Methylation (WGBS/array) | CpG methylation fraction | ~450K–28M sites |
| ATAC-seq | Chromatin accessibility | ~200K peaks |

---

## 3. Architecture A: MOFA+ (Probabilistic Matrix Factorization)

```python
# omics/mofa_integrator.py

import mofax
import pandas as pd
from pathlib import Path

class MOFAIntegrator:
    """
    Wraps MOFA+ for multi-omics factor analysis.

    MOFA+ learns shared and modality-specific latent factors Z
    that explain the variance across all omics modalities.

    Reference: Argelaguet et al. 2020, Genome Biology
    ASSUMPTION: Linear factor model is adequate for the data structure.
    For highly non-linear relationships, use VAE (Architecture B).
    """

    def __init__(
        self,
        n_factors: int = 20,
        convergence_mode: str = "fast",
        use_gpu: bool = True
    ):
        self.n_factors = n_factors
        self.convergence_mode = convergence_mode
        self.use_gpu = use_gpu

    def train(
        self,
        omics_dict: dict,     # {"transcriptomics": df, "proteomics": df, ...}
        output_dir: Path
    ) -> mofax.mofa_model:
        """
        omics_dict values: DataFrames with shape [n_samples, n_features]
        All DataFrames must share the same sample index.
        """
        import mofapy2.run.entry_point as ep
        ent = ep.entry_point()

        # Register modalities
        for modality_name, df in omics_dict.items():
            ent.set_data_matrix(
                [[df.values]],
                likelihoods=["gaussian"],   # use "bernoulli" for binary data
                views_names=[modality_name],
                groups_names=["group1"]
            )

        ent.set_model_options(
            factors=self.n_factors,
            likelihoods=["gaussian"] * len(omics_dict),
            spikeslab_factors=True,       # sparse factors for interpretability
            spikeslab_weights=True
        )
        ent.set_train_options(
            convergence_mode=self.convergence_mode,
            gpu_mode=self.use_gpu,
            seed=42
        )
        ent.build()
        ent.run()
        ent.save(str(output_dir / "mofa_model.hdf5"))
        return mofax.load_model(str(output_dir / "mofa_model.hdf5"))

    def get_factors(self, model: mofax.mofa_model) -> pd.DataFrame:
        """Returns sample factor matrix Z: [n_samples, n_factors]"""
        return model.get_factors(df=True)

    def get_weights(self, model: mofax.mofa_model) -> dict:
        """Returns feature weights per modality: W [n_features, n_factors]"""
        return {
            view: model.get_weights(views=view, df=True)
            for view in model.get_views()
        }
```

---

## 4. Architecture B: Multi-Modal Variational Autoencoder

```python
# omics/multimodal_vae.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

class ModalityEncoder(nn.Module):
    """Modality-specific encoder: maps high-dim omics to latent contribution."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: list):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU()]
            prev = h
        self.net = nn.Sequential(*layers)
        self.mu_head = nn.Linear(prev, latent_dim)
        self.logvar_head = nn.Linear(prev, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu_head(h), self.logvar_head(h)


class ModalityDecoder(nn.Module):
    """Modality-specific decoder: reconstructs omics from shared latent."""

    def __init__(self, latent_dim: int, output_dim: int, hidden_dims: list):
        super().__init__()
        layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU()]
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MultiModalVAE(nn.Module):
    """
    Multi-modal VAE with product-of-experts (PoE) posterior aggregation.

    Each modality contributes a Gaussian posterior factor.
    The joint posterior is the normalized product of all factors (PoE).
    Missing modalities are handled by using only available encoders.

    Reference: Wu & Goodman 2018 (Multimodal Generative Models)
    ASSUMPTION: Gaussian likelihood for all modalities (simplified; 
    count data from RNA-seq may benefit from negative binomial likelihood).
    """

    def __init__(self, modality_dims: Dict[str, int], latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim

        hidden = [512, 256]
        self.encoders = nn.ModuleDict({
            mod: ModalityEncoder(dim, latent_dim, hidden)
            for mod, dim in modality_dims.items()
        })
        self.decoders = nn.ModuleDict({
            mod: ModalityDecoder(latent_dim, dim, hidden)
            for mod, dim in modality_dims.items()
        })

    def product_of_experts(
        self,
        mus: torch.Tensor,       # [M, batch, D]
        logvars: torch.Tensor    # [M, batch, D]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Combines M Gaussian posteriors via Product of Experts.
        Joint variance = 1 / Σ_m (1/σ_m^2)
        Joint mean     = σ_joint^2 * Σ_m (μ_m / σ_m^2)
        """
        precisions = torch.exp(-logvars)                # [M, batch, D]
        joint_precision = precisions.sum(dim=0)         # [batch, D]
        joint_logvar = -torch.log(joint_precision + 1e-8)
        joint_mu = (mus * precisions).sum(dim=0) / (joint_precision + 1e-8)
        return joint_mu, joint_logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, inputs: Dict[str, torch.Tensor]) -> dict:
        """
        inputs: dict of {modality_name: tensor [batch, dim]}
        Returns: reconstructions, latent z, mu, logvar
        """
        mus, logvars = [], []
        for mod, x in inputs.items():
            mu, logvar = self.encoders[mod](x)
            mus.append(mu)
            logvars.append(logvar)

        mus = torch.stack(mus)          # [M, batch, D]
        logvars = torch.stack(logvars)
        joint_mu, joint_logvar = self.product_of_experts(mus, logvars)
        z = self.reparameterize(joint_mu, joint_logvar)

        reconstructions = {
            mod: self.decoders[mod](z) for mod in inputs
        }
        return {
            "z": z,
            "mu": joint_mu,
            "logvar": joint_logvar,
            "reconstructions": reconstructions
        }

    def elbo_loss(
        self,
        inputs: Dict[str, torch.Tensor],
        outputs: dict,
        beta: float = 1.0   # beta-VAE weighting of KL term
    ) -> dict:
        # Reconstruction losses (MSE used; NLL preferred for count data)
        recon_loss = sum(
            F.mse_loss(outputs["reconstructions"][mod], x)
            for mod, x in inputs.items()
        ) / len(inputs)

        # KL divergence: KL(q(z|x) || p(z)) with p(z) = N(0, I)
        kl_loss = -0.5 * (
            1 + outputs["logvar"] - outputs["mu"].pow(2) - outputs["logvar"].exp()
        ).mean()

        total_loss = recon_loss + beta * kl_loss
        return {"total": total_loss, "recon": recon_loss, "kl": kl_loss}
```

---

## 5. Pathway-Level Integration Pipeline

```
Multi-omics latent z [batch, D]
        │
        ▼
Gene-level projection
  (decoder → gene expression hat)
        │
        ▼
Pathway membership mask
  (MSigDB Hallmarks, Reactome)
        │
        ▼
PathwayAggregator (attention pooling)
        │
        ▼
Pathway score vector [batch, P]
  P = number of pathways (e.g., 50 Hallmarks)
        │
        ▼
Downstream: Phase Predictor / RL state
```

---

## 6. Missing Modality Handling

| Scenario | Strategy |
|---|---|
| One modality missing at test time | PoE uses only available encoders |
| Modality missing for subset of samples | Masked training with availability flags |
| All modalities missing | Reject sample; do not impute |
| Partial gene coverage (platform mismatch) | Intersection of measured genes; flag gap |

> [!WARNING]
> Missing data imputation in multi-omics analysis is an active research area. The PoE approach handles *modality-level* missingness but not *feature-level* missingness (e.g., unmeasured genes). Feature-level imputation (e.g., via MAGIC or kNN) introduces additional assumptions and biases.
