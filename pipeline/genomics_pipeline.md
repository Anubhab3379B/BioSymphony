# Genomics Data Pipeline Design

**Module**: `biosymphony-data`  
**Version**: 2.0.0-alpha

---

## 1. Pipeline Overview

The genomics pipeline transforms raw sequencing data into normalized gene expression matrices suitable for downstream modeling. The pipeline is implemented as a **Snakemake DAG** for full reproducibility and parallel execution.

```
Raw Data Sources
      │
      ├─── FASTQ (bulk RNA-seq, WGS, WES)
      ├─── GEO (GEOparse API)
      └─── TCGA (TCGA-biolinks / GDC API)
            │
            ▼
     ┌─────────────────┐
     │  Quality Control │  FastQC + MultiQC
     └────────┬────────┘
              │
     ┌────────▼────────┐
     │   Adapter Trim  │  Trim Galore / Fastp
     └────────┬────────┘
              │
     ┌────────▼────────────────────────────┐
     │   Alignment (fork by data type)      │
     │   RNA-seq  → STAR  (splicing-aware)  │
     │   WGS/WES  → BWA-MEM2               │
     └────────┬────────────────────────────┘
              │
     ┌────────▼────────────────────────────┐
     │        Post-Alignment QC            │
     │   Picard (MarkDuplicates, metrics)  │
     │   samtools flagstat                 │
     └────────┬────────────────────────────┘
              │
      ┌───────┴──────┐
      │              │
  RNA-seq          WGS/WES
      │              │
┌─────▼─────┐  ┌─────▼─────────────┐
│Quantify   │  │Variant Calling     │
│Salmon/RSEM│  │GATK HaplotypeCaller│
└─────┬─────┘  │BQSR + Genotyping   │
      │        └─────┬──────────────┘
      │              │
      └──────┬───────┘
             │
    ┌────────▼──────────────────────────────┐
    │        Normalization / Integration     │
    │  Count matrix → DESeq2 VST             │
    │  OR TMM (edgeR) for cross-sample       │
    │  Quantile normalization if multi-batch  │
    │  Batch correction: ComBat-seq           │
    └────────┬──────────────────────────────┘
             │
    ┌────────▼──────────────────────────────┐
    │          Feature Store                 │
    │  Parquet files + DVC versioning        │
    │  AnnData (.h5ad) for scanpy compat.    │
    └───────────────────────────────────────┘
```

---

## 2. GEO / TCGA Dataset Integration

### GEO Integration
```python
# pipeline/ingest/geo_downloader.py

import GEOparse
import pandas as pd
from pathlib import Path

class GEOIngester:
    """
    Downloads and parses GEO Series (GSE) into normalized expression tables.
    Assumption: Data is bulk RNA-seq or microarray. Single-cell requires
    additional preprocessing (not covered here).
    """

    def __init__(self, accession: str, output_dir: Path):
        self.accession = accession
        self.output_dir = output_dir

    def download(self) -> Path:
        gse = GEOparse.get_GEO(geo=self.accession, destdir=str(self.output_dir))
        return self._parse_to_matrix(gse)

    def _parse_to_matrix(self, gse) -> pd.DataFrame:
        """
        Extract expression matrix from GSM samples.
        Returns: DataFrame [n_samples x n_genes]
        """
        tables = []
        for gsm_name, gsm in gse.gsms.items():
            if gsm.table is not None:
                col = gsm.table.set_index("ID_REF")["VALUE"].rename(gsm_name)
                tables.append(col)
        matrix = pd.concat(tables, axis=1).T
        matrix.index.name = "sample_id"
        return matrix
```

### TCGA Integration
```python
# pipeline/ingest/tcga_downloader.py

# Uses TCGAbiolinks R package via rpy2
# Reference: Colaprico et al., 2016, Nucleic Acids Research

import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
pandas2ri.activate()

def download_tcga_expression(
    project: str = "TCGA-BRCA",
    data_type: str = "Gene Expression Quantification",
    workflow: str = "STAR - Counts"
) -> "pd.DataFrame":
    """
    Downloads TCGA RNA-seq count data via TCGAbiolinks.
    ASSUMPTION: Data is already aligned and quantified by GDC pipeline.
    Returns raw counts — normalization done downstream.
    """
    r_code = f"""
    library(TCGAbiolinks)
    query <- GDCquery(
        project = "{project}",
        data.category = "Transcriptome Profiling",
        data.type = "{data_type}",
        workflow.type = "{workflow}"
    )
    GDCdownload(query)
    data <- GDCprepare(query)
    assay(data)  # returns count matrix [genes x samples]
    """
    result = ro.r(r_code)
    return pandas2ri.rpy2py(result)
```

---

## 3. Normalization Strategy

| Scenario | Method | Rationale |
|---|---|---|
| Within-study RNA-seq | DESeq2 VST | Variance-stabilizing; preserves count structure |
| Cross-study RNA-seq | Quantile + ComBat-seq | Removes batch effects conservatively |
| Small sample (n < 10) | TMM (edgeR) | More robust with few samples |
| Microarray | RMA | Standard for Affymetrix; background correction |
| Cross-modality | MOFA+ latent factorization | Learns shared variation across modalities |

> [!NOTE]
> **Assumption**: All normalization methods assume samples are processed comparably. Cross-platform normalization (e.g., mixing microarray with RNA-seq) introduces systematic biases and should be done only with validated harmonization tools (e.g., SCAN-UPC).

---

## 4. Snakemake Workflow (Skeleton)

```python
# pipeline/Snakefile

configfile: "config/pipeline_config.yaml"

rule all:
    input:
        expand("results/feature_store/{sample}_normalized.parquet",
               sample=config["samples"])

rule fastqc:
    input: "data/raw/{sample}.fastq.gz"
    output: "results/qc/{sample}_fastqc.html"
    shell: "fastqc {input} -o results/qc/"

rule trim:
    input: "data/raw/{sample}.fastq.gz"
    output: "data/trimmed/{sample}_trimmed.fastq.gz"
    shell: "trim_galore --dont_gzip {input} -o data/trimmed/"

rule align_star:
    input: "data/trimmed/{sample}_trimmed.fastq.gz"
    output: "results/aligned/{sample}.bam"
    params:
        genome_dir=config["star_genome"],
        threads=config["threads"]
    shell:
        "STAR --runThreadN {params.threads} "
        "--genomeDir {params.genome_dir} "
        "--readFilesIn {input} "
        "--outSAMtype BAM SortedByCoordinate "
        "--outFileNamePrefix results/aligned/{wildcards.sample}"

rule quantify_salmon:
    input: "results/aligned/{sample}.bam"
    output: "results/quant/{sample}_quant.sf"
    params: index=config["salmon_index"]
    shell: "salmon quant -a {input} -l A -i {params.index} -o results/quant/{wildcards.sample}"

rule normalize:
    input: expand("results/quant/{sample}_quant.sf", sample=config["samples"])
    output: "results/feature_store/normalized_matrix.parquet"
    script: "scripts/normalize_deseq2.R"
```

---

## 5. Feature Store Schema

```python
# Feature store stores AnnData objects for scanpy compatibility

import anndata as ad
import pandas as pd
import numpy as np

def build_anndata(
    count_matrix: pd.DataFrame,  # [n_obs x n_vars]
    obs_metadata: pd.DataFrame,  # sample metadata
    var_metadata: pd.DataFrame,  # gene metadata
    normalization: str
) -> ad.AnnData:
    adata = ad.AnnData(
        X=count_matrix.values,
        obs=obs_metadata,
        var=var_metadata,
        uns={
            "normalization": normalization,
            "pipeline_version": "2.0.0",
            "git_hash": get_git_hash()  # reproducibility
        }
    )
    return adata
```

---

## 6. Quality Control Checkpoints

| Stage | Check | Threshold |
|---|---|---|
| Raw FASTQ | Phred quality score | Mean Q ≥ 28 |
| Post-trim | Remaining adapter content | < 1% |
| Alignment | Uniquely mapped reads | ≥ 70% |
| Quantification | Gene detection rate | ≥ 10,000 genes detected |
| Normalization | Inter-sample correlation | Pearson r ≥ 0.85 |
| Batch correction | PCA cluster merge | Visual QC + PVCA < 0.1 |

> [!WARNING]
> Samples failing QC thresholds are flagged and excluded from downstream modeling. Manual review is required before exclusion to avoid inadvertent removal of biologically informative outliers.
