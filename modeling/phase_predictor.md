# Phase Predictor: Modeling Design

**Module**: `biosymphony-predictor`  
**Version**: 2.0.0-alpha

---

## 1. Scientific Motivation

The Phase Predictor learns to anticipate the **future molecular state** of a cell given its recent trajectory. This is analogous to predicting the next point on a trajectory in phase space, framed as a sequence-to-vector regression problem.

**Key assumption**: Temporal gene expression changes contain sufficient signal to predict near-future molecular state. This assumption is grounded in the existence of gene regulatory cascades (e.g., transcription factor binding → mRNA → protein) with characteristic delay timescales.

---

## 2. Input / Output Specification

```
Input:
  Sequence of latent molecular state vectors
  Shape: [batch, T_in, D_latent]
  where T_in = context window (e.g., 8 time points)
        D_latent = latent space dimensionality (e.g., 128)

Output:
  Predicted next state vector
  Shape: [batch, D_latent]
  + Uncertainty estimate (scalar per prediction)
```

---

## 3. Architecture A: Multi-Layer LSTM with Attention

```python
# modeling/phase_predictor_lstm.py

import torch
import torch.nn as nn

class LSTMPhasePredictor(nn.Module):
    """
    Multi-layer LSTM with temporal self-attention for molecular state prediction.

    Design rationale:
    - LSTMs capture sequential dependencies naturally
    - Attention allows the model to weigh which time points matter most
    - Dropout provides regularization for small biological datasets
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 3,
        output_dim: int = 128,
        dropout: float = 0.2
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        # Self-attention over time steps
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        # Uncertainty head (MCDropout approach)
        self.uncertainty_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """
        x: [batch, T, D_in]
        Returns: (prediction [batch, D_out], uncertainty [batch])
        """
        lstm_out, _ = self.lstm(x)              # [batch, T, hidden]
        attn_out, attn_weights = self.attention(
            lstm_out, lstm_out, lstm_out
        )                                        # [batch, T, hidden]
        attn_out = self.layer_norm(lstm_out + attn_out)
        context = attn_out[:, -1, :]            # take last time step
        prediction = self.output_head(context)
        uncertainty = torch.sigmoid(self.uncertainty_head(context)).squeeze(-1)

        if return_attention:
            return prediction, uncertainty, attn_weights
        return prediction, uncertainty
```

---

## 4. Architecture B: Bio-Adapted Transformer

```python
# modeling/phase_predictor_transformer.py

import torch
import torch.nn as nn
import math

class TemporalPositionalEncoding(nn.Module):
    """
    Positional encoding using actual time deltas (not just position index).
    More biologically faithful — accounts for unequal sampling intervals.
    """
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.d_model = d_model

    def forward(self, x: torch.Tensor, time_deltas: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, T, D]
        time_deltas: [batch, T] — time elapsed between measurements (hours)
        """
        B, T, D = x.shape
        pe = torch.zeros(B, T, D, device=x.device)
        pos = time_deltas.unsqueeze(-1)          # [B, T, 1]
        div_term = torch.exp(
            torch.arange(0, D, 2, device=x.device).float()
            * (-math.log(10000.0) / D)
        )
        pe[:, :, 0::2] = torch.sin(pos * div_term)
        pe[:, :, 1::2] = torch.cos(pos * div_term)
        return x + pe


class TransformerPhasePredictor(nn.Module):
    """
    Transformer encoder for molecular trajectory modeling.
    Uses time-delta positional encoding for irregular sampling.
    """

    def __init__(
        self,
        input_dim: int = 128,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        dim_feedforward: int = 512,
        output_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = TemporalPositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True       # Pre-LN for training stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, output_dim)
        )
        self.uncertainty_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, time_deltas: torch.Tensor):
        B, T, _ = x.shape
        x = self.input_proj(x)
        x = self.pos_enc(x, time_deltas)
        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        encoded = self.encoder(x)
        cls_repr = encoded[:, 0, :]             # CLS token output
        prediction = self.output_head(cls_repr)
        uncertainty = torch.sigmoid(self.uncertainty_head(cls_repr)).squeeze(-1)
        return prediction, uncertainty
```

---

## 5. Graph Neural Network — Gene Interaction Modeling

```python
# modeling/gene_gnn.py

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool
from torch_geometric.data import Data

class GeneInteractionGNN(nn.Module):
    """
    Graph Attention Network v2 over gene interaction graph.

    Graph construction:
    - Nodes: Genes (n_genes ≈ 20,000 for human)
    - Edges: Protein-protein interactions from STRING DB (confidence ≥ 0.7)
             OR transcription factor binding from JASPAR / ENCODE
    - Node features: Current expression values (scalar per gene)
    - Edge weights: STRING combined score

    Reference: Brandes et al. 2022 (GeneFormer), Szklarczyk et al. 2021 (STRING)
    """

    def __init__(
        self,
        node_feat_dim: int = 1,       # expression value
        hidden_dim: int = 64,
        output_dim: int = 128,
        num_layers: int = 3,
        heads: int = 4
    ):
        super().__init__()
        self.input_proj = nn.Linear(node_feat_dim, hidden_dim)
        self.convs = nn.ModuleList([
            GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // heads,
                heads=heads,
                edge_dim=1,           # edge weight feature
                dropout=0.1,
                concat=True           # concat multi-head outputs
            )
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, data: Data) -> torch.Tensor:
        """
        data.x: [N_genes, node_feat_dim]
        data.edge_index: [2, E]
        data.edge_attr: [E, 1]
        data.batch: [N_genes] (for batching)
        Returns: graph-level embedding [batch_size, output_dim]
        """
        x = self.input_proj(data.x)
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, data.edge_index, data.edge_attr)
            x = norm(x + x_new)       # residual connection
            x = F.gelu(x)
        graph_repr = global_mean_pool(x, data.batch)
        return self.output_proj(graph_repr)
```

---

## 6. Pathway-Level Aggregation

```python
# modeling/pathway_aggregator.py

import torch
import torch.nn as nn
from typing import Dict, List

class PathwayAggregator(nn.Module):
    """
    Aggregates gene-level representations into pathway-level scores.

    Uses gene set definitions from MSigDB Hallmarks or Reactome.
    ASSUMPTION: Gene set membership is a reasonable proxy for
    pathway activity. This ignores post-translational regulation.

    Reference: Liberzon et al. 2015 (MSigDB), Fabregat et al. 2018 (Reactome)
    """

    def __init__(
        self,
        gene_to_pathway: Dict[str, List[int]],  # gene_id → [pathway_indices]
        n_pathways: int = 50,                    # e.g., 50 MSigDB Hallmarks
        gene_embedding_dim: int = 64,
        pathway_dim: int = 32
    ):
        super().__init__()
        self.gene_to_pathway = gene_to_pathway
        self.n_pathways = n_pathways
        # Learnable aggregation weights per pathway
        self.pathway_attention = nn.Parameter(
            torch.randn(n_pathways, gene_embedding_dim)
        )
        self.pathway_proj = nn.Linear(gene_embedding_dim, pathway_dim)

    def forward(
        self,
        gene_embeddings: torch.Tensor,  # [batch, n_genes, gene_dim]
        membership_mask: torch.Tensor    # [n_pathways, n_genes] binary mask
    ) -> torch.Tensor:
        """
        Returns: pathway_scores [batch, n_pathways, pathway_dim]
        """
        # Attention-weighted pooling within each pathway
        attn_logits = torch.einsum(
            'bgd,pd->bpg', gene_embeddings, self.pathway_attention
        )                                           # [batch, n_pathways, n_genes]
        # Mask out genes not in each pathway
        mask = membership_mask.unsqueeze(0)         # [1, n_pathways, n_genes]
        attn_logits = attn_logits.masked_fill(~mask.bool(), float('-inf'))
        attn_weights = torch.softmax(attn_logits, dim=-1)
        pathway_repr = torch.einsum(
            'bpg,bgd->bpd', attn_weights, gene_embeddings
        )                                           # [batch, n_pathways, gene_dim]
        return self.pathway_proj(pathway_repr)      # [batch, n_pathways, pathway_dim]
```

---

## 7. Uncertainty Quantification

Two complementary approaches are implemented:

### A. MC Dropout (epistemic uncertainty)
```python
def predict_with_uncertainty(
    model: nn.Module,
    x: torch.Tensor,
    n_samples: int = 50
) -> tuple:
    model.train()  # Keep dropout active
    predictions = []
    with torch.no_grad():
        for _ in range(n_samples):
            pred, _ = model(x)
            predictions.append(pred)
    preds = torch.stack(predictions)   # [n_samples, batch, D]
    mean = preds.mean(dim=0)
    variance = preds.var(dim=0)
    return mean, variance
```

### B. Deep Ensembles
- Train 5 independent models with different random seeds
- Combine predictions via mixture of Gaussians
- Higher computational cost but more reliable than MC Dropout

---

## 8. Training Protocol

```yaml
# config/predictor_config.yaml
model:
  architecture: "transformer"  # or "lstm"
  input_dim: 128
  d_model: 256
  nhead: 8
  num_encoder_layers: 4
  dropout: 0.1

training:
  loss: "mse"                 # MSE on latent state prediction
  optimizer: "adamw"
  learning_rate: 1.0e-4
  weight_decay: 0.01
  scheduler: "cosine_warmup"
  warmup_steps: 500
  max_epochs: 200
  patience: 20               # early stopping
  gradient_clip: 1.0
  seed: 42
  batch_size: 64

data:
  context_window: 8          # number of past time points
  prediction_horizon: 1      # predict 1 step ahead
  train_val_test_split: [0.7, 0.15, 0.15]
```
