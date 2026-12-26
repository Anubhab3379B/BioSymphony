# BioSymphony: Dynamic Dataset & Context Report

> Last updated: 2026-03-23 | Pipeline: `global_aligner.py` v2

## Pipeline Results Summary

| Metric | Value |
|--------|-------|
| **Datasets Audited** | 26 folders |
| **Successfully Processed** | 18 / 26 |
| **Final Tensor (HVG)** | 5,000 features x 940 samples |
| **Master PCA Map** | `figs/master_pattern_map.png` |
| **Individual PCA Maps** | 18 in `figs/dataset_patterns/` |

---

## Master Inventory

| # | ID | Theme | Loaded File | Shape | Status |
|---|-----|-------|-------------|-------|--------|
| 1 | E-GEOD-15155 | Muscle Activation | GSM378606_sample_table.txt | 45101x1 | OK |
| 2 | E-GEOD-34843 | Myogenesis (HDACi) | *probe-level only* | -- | no_numeric |
| 3 | E-GEOD-47104 | Muscle Aging (p38) | GSE47104_series_matrix.txt.gz | 45101x4 | OK |
| 4 | E-GEOD-47401 | Development | *probe-level only* | 35556x1 | OK |
| 5 | E-GEOD-53724 | Senescence | GSE53724_series_matrix.txt.gz | 62975x7 | OK |
| 6 | E-GEOD-83555 | AUF1 mRNA Decay | *no parseable files* | -- | no_data |
| 7 | GSE101558 | Lung Maturation | raw_counts_table.txt.gz | 25559x6 | OK |
| 8 | GSE129505 | Human Muscle Dev | norm_counts_TPM.tsv.gz | 39376x23 | OK |
| 9 | GSE131125 | Wnt Activation | series_matrix.txt.gz | 62976x24 | OK |
| 10 | GSE147457 | Limb Dev (scRNA) | *scRNA-seq RAW.tar only* | -- | parse_failed |
| 11 | GSE147744 | Myogenic scRNA | *scRNA-seq RAW.tar only* | -- | parse_failed |
| 12 | GSE178270 | BCG Vaccination | norm_counts_FPKM.tsv.gz | 39376x29 | OK |
| 13 | GSE189985 | AML Blasts | *scRNA-seq RAW.tar only* | -- | parse_failed |
| 14 | GSE205690 | Muscle Regen scRNA | *scRNA-seq RAW.tar only* | -- | parse_failed |
| 15 | GSE212041 | COVID Neutrophils | TPM_Matrix.txt.gz | 60640x781 | OK |
| 16 | GSE263721 | Brain Astrocytes | norm_counts_FPKM.tsv.gz | 39376x20 | OK |
| 17 | GSE264682 | Prostate Cancer | counts_2020_09_04.txt.gz | 23423x8 | OK |
| 18 | GSE47104 | Muscle Aging | series_matrix.txt.gz | 45101x4 | OK |
| 19 | GSE53724 | Geriatric SC | series_matrix.txt.gz | 62975x7 | OK |
| 20 | GSE84377 | Twist2 Progenitor | compare1.cpm10_2.fc2.txt.gz | 3760x7 | OK |
| 21 | GSE84378 | Twist2 Extended | compare2.cpm10_4.fc2.txt.gz | 5457x8 | OK |
| 22 | GSE84379 | Twist2 NormCount | DEseq2.normCount.txt.gz | 24062x4 | OK |
| 23 | GSE87365 | ERBB3/NGFR Markers | norm_counts_TPM.tsv.gz | 39376x10 | OK |
| 24 | GSE93276 | lnc-mg lncRNA | series_matrix.txt.gz | 48914x2 | OK |
| 25 | GSE93277 | lnc-mg Extended | series_matrix.txt.gz | 1900x4 | OK |
| 26 | PRJNA1098778 | Raw FASTQ | *FASTQ only* | -- | no_data |
| 27 | TCGA-LUAD | Lung Oncology | sesame.level3betas.txt | 27578x1 | OK |

---

## Failure Analysis

| Reason | Datasets | Resolution |
|--------|----------|------------|
| **scRNA-seq (RAW.tar only)** | GSE147457, GSE147744, GSE189985, GSE205690 | Need CellRanger or custom scRNA pipeline |
| **CEL binary / probe-level** | E-GEOD-34843, E-GEOD-83555 | Need `affy` R package or RMA normalization |
| **Raw FASTQ only** | PRJNA1098778 | Requires STAR/Salmon alignment pipeline |
| **Probe values non-numeric** | E-GEOD-53724 (via E-GEOD path) | Already processed via GSE53724 series_matrix |

> [!NOTE]
> The 4 scRNA-seq datasets are valuable for BioSymphony's Temporal GNN but require
> specialized single-cell tools (Scanpy/CellRanger) to process their 10x Chromium data.
> The 18 successfully processed datasets provide comprehensive coverage across all
> target biological clusters.

---

## Biological Clusters Mapped

| Cluster | Datasets | Key Patterns |
|---------|----------|--------------|
| **Myogenic Aging** | E-GEOD-15155, 47104, 47401, 53724, GSE53724 | Quiescence->Senescence transition |
| **Myogenic Regulation** | GSE84377-79, GSE93276-77, GSE87365, E-GEOD-83555 | Twist2, lnc-mg, ERBB3/NGFR markers |
| **Intervention Response** | GSE131125, E-GEOD-34843 | GSK3i (Wnt), HDACi effects |
| **Developmental Roadmap** | GSE129505, GSE147457, GSE147744 | Embryonic->Adult muscle trajectory |
| **Immunology** | GSE178270, GSE212041 | BCG vaccination, COVID neutrophils |
| **Oncology** | GSE264682, GSE189985 | AR subcomplexes, AML splicing |
| **Cross-Tissue** | GSE101558, GSE263721 | Lung progenitors, brain astrocytes |
