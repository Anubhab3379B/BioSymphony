# BioSymphony Glossary of Terms

Definitions of core concepts used throughout the BioSymphony system.

---

## Biological Terms

**Attractor (Biological)**
A stable cell state that a cellular system naturally returns to after small perturbations. In the Waddington landscape, attractors correspond to differentiated cell types or stable disease states (e.g., a cancer subtype). See also: *Fixed Point*.

**Attractor Basin**
The region of phase space from which all trajectories converge toward a given attractor. Cells starting within the healthy attractor basin tend to remain healthy; cells in the disease attractor basin remain diseased unless perturbed.

**Disease Phase**
A qualitatively distinct period during disease progression with characteristic molecular signatures:
- **Incubation**: Near-normal expression; early dysregulation; sub-clinical
- **Escalation**: Rapid increase in pathological markers; symptom onset
- **Plateau**: Stabilized (but pathological) gene expression pattern
- **Decline / Recovery**: Expression trends returning toward healthy range (or terminal progression)

**Gene Expression**
The level of activity of a gene, measured as mRNA abundance (via RNA-seq) or protein abundance (via proteomics). High expression means more copies of a gene product are being made.

**Gene Regulatory Network (GRN)**
The network of interactions between transcription factors and their target genes, determining which genes are active under which cellular conditions.

**Pseudo-time (Pseudotime)**
A computed ordering of cells along a developmental or disease trajectory, inferred from transcriptomic similarity rather than actual time stamps. Used when longitudinal data is unavailable (e.g., TCGA cross-sectional samples). Tools: Monocle3, Diffusion Pseudotime (DPT).

**Transcription Factor (TF)**
A protein that binds to specific DNA sequences and controls whether nearby genes are transcribed. TFs are key regulators in gene expression cascades.

**Waddington Landscape**
A conceptual model (Waddington, 1957) depicting cell fate as a ball rolling down a hilly landscape. Valleys represent stable cell states; hills represent transition barriers. BioSymphony computes a mathematical analog of this landscape from data.

---

## Mathematical / ML Terms

**Actor-Critic (RL)**
A reinforcement learning architecture where an *actor* network selects actions (the policy π) and a *critic* network estimates the expected return (value function V). PPO is an actor-critic algorithm.

**AnnData**
A data structure from the `anndata` Python library for storing annotated multi-dimensional datasets. Standard in single-cell bioinformatics (scanpy). Stores: expression matrix `X`, sample metadata `obs`, feature metadata `var`, and unstructured data `uns`.

**Cosine Similarity**
A metric measuring the angle between two vectors: `cos(θ) = (A · B) / (|A| |B|)`. Used to measure whether two predicted molecular state vectors point in the same direction.

**Diffusion Coefficient (σ)**
In the SDE `ds = f dt + σ dW`, σ controls the magnitude of random fluctuations around the deterministic trajectory. State-dependent σ allows noise to vary with cellular context.

**ELBO (Evidence Lower BOund)**
The training objective for Variational Autoencoders. Maximising the ELBO is equivalent to minimising reconstruction error plus a KL divergence penalty: `ELBO = E[log p(x|z)] − KL(q(z|x) || p(z))`.

**Fixed Point**
A state `s*` where `ds/dt = 0` — the dynamical system is at rest. Stable fixed points are attractors; unstable fixed points are saddle points or repellers.

**GAE (Generalised Advantage Estimation)**
A technique in PPO that computes a low-variance estimate of the advantage function by exponentially discounting TD errors: `A_t = Σ_{l≥0} (γλ)^l δ_{t+l}`. Balances bias (λ→0) and variance (λ→1).

**GATv2 (Graph Attention Network v2)**
An improved graph neural network layer (Brody et al. 2021) that applies dynamic attention to edges. Used in BioSymphony's GNN to weight gene interactions by their relevance to the current expression state.

**KL Divergence**
A measure of how different distribution Q is from reference distribution P: `KL(Q||P) = Σ Q(x) log(Q(x)/P(x))`. In VAE training, the KL term regularises the latent space toward a standard normal prior.

**Latent Space**
A compressed, lower-dimensional representation of data learned by an encoder (e.g., VAE). In BioSymphony, the latent space `ℝ^128` represents the molecular state of a cell more compactly than the full ~20,000-gene expression vector.

**Lyapunov Exponent**
Characterises the sensitivity of a dynamical system to initial conditions. A negative maximum Lyapunov exponent indicates a stable attractor; a positive value indicates chaos or instability.

**MMD (Maximum Mean Discrepancy)**
A statistical test for whether two sets of samples come from the same distribution. Used to evaluate whether BioSymphony's simulated trajectories resemble real observed trajectories.

**MDP (Markov Decision Process)**
A mathematical framework for sequential decision-making: `(S, A, T, R, γ)` where S = states, A = actions, T = transition dynamics, R = reward function, γ = discount factor.

**MCDropout (Monte Carlo Dropout)**
A technique for estimating epistemic uncertainty: keep dropout active at test time and run `n` forward passes. The variance across predictions estimates model uncertainty.

**MOFA+ (Multi-Omics Factor Analysis v2)**
A probabilistic matrix factorisation method that learns shared and modality-specific latent factors across multiple omics layers. Provides interpretable, sparse factors linked to biological processes. Reference: Argelaguet et al. 2020.

**Neural ODE**
A continuous-depth neural network where the dynamics `dz/dt = f_θ(z, t)` are parameterised by a neural network, and the state is evolved by an ODE solver. Reference: Chen et al. 2018 (NeurIPS).

**PoE (Product of Experts)**
A method for combining multiple probabilistic estimates into a joint estimate. In multi-modal VAEs, each modality's encoder produces a Gaussian posterior; PoE combines them into a joint posterior by multiplying probability densities (equivalent to summing precision-weighted means).

**PPO (Proximal Policy Optimisation)**
An on-policy RL algorithm that clips the policy update ratio to prevent excessively large updates, improving stability: `L^{CLIP}(θ) = min(r_t A_t, clip(r_t, 1−ε, 1+ε) A_t)`. Reference: Schulman et al. 2017.

**SDE (Stochastic Differential Equation)**
An ODE augmented with a noise term: `ds = f(s,t) dt + σ(s,t) dW`. Used to model stochastic gene expression and noise-driven attractor transitions. Solved numerically via Euler-Maruyama.

**SHAP (SHapley Additive exPlanations)**
A game-theory-based framework for model interpretability. Assigns each feature a contribution score to a given prediction, allowing identification of which latent dimensions (potentially mapped to genes/pathways) drive a given intervention decision.

**Transformer (Temporal)**
An attention-based sequence model (Vaswani et al. 2017) adapted for molecular trajectory data. BioSymphony uses time-delta positional encoding instead of fixed position encoding, to account for irregularly sampled biological data.

**VAE (Variational Autoencoder)**
A generative model that encodes data to a latent distribution `q(z|x)` and decodes from the latent space back to data `p(x|z)`. Trained by maximising the ELBO. Reference: Kingma & Welling 2013.

---

## Tools & Databases

| Term | Meaning |
|---|---|
| **DVC** | Data Version Control — Git-compatible versioning for datasets and model files |
| **GEO** | Gene Expression Omnibus — NCBI repository for gene expression datasets |
| **JASPAR** | Database of transcription factor DNA-binding profiles |
| **MLflow** | Open-source ML experiment tracking platform |
| **MSigDB** | Molecular Signatures Database — curated gene sets (Hallmarks, C2, GO, etc.) |
| **Reactome** | Manually curated biological pathway database |
| **scanpy** | Python toolkit for single-cell RNA-seq analysis (built on AnnData) |
| **Snakemake** | Workflow management system for reproducible data analysis pipelines |
| **STRING DB** | Protein-protein interaction database with confidence-scored edges |
| **TCGA** | The Cancer Genome Atlas — NIH pan-cancer multi-omics dataset |
| **W&B** | Weights & Biases — cloud-based ML experiment tracking and visualisation |
