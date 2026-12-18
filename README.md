# Fragment-Based Explainable AI for Pathogen-Selective Antimicrobial Drug Design

**Data analysis repository**

## Overview

This repository contains the data analysis pipeline, extracted fragment datasets, and figure-generating code for the manuscript *"Fragment-Based Explainable AI for Pathogen-Selective Antimicrobial Drug Design"* submitted to ACS Infectious Diseases. The work decomposes molecular predictions from per-pathogen Relational Graph Convolutional Network (R-GCN) models into per-fragment contribution scores using Substructure Mask Explanation (SME), then extracts pathogen-selective scaffolds and substituents for three pathogen classes:

- **S. aureus** (Gram-positive bacteria)
- **E. coli** (Gram-negative bacteria)
- **C. albicans** (Fungi)

External validation is performed on ~100,000 high-throughput screening compounds from the European Chemical Biology Database (ECBD).

> **Model checkpoints and data archive (Zenodo, cited in the paper):** [https://zenodo.org/records/18445864](https://zenodo.org/records/18445864)
>
> **Companion repository (model development and training):** [https://github.com/MujeebOnawole/Antimicrobial_XAI](https://github.com/MujeebOnawole/Antimicrobial_XAI)

## Key results

### Model performance on the held-out test split (Table 2)

| Metric | *S. aureus* | *E. coli* | *C. albicans* |
|---|---|---|---|
| ROC-AUC | 0.904 | 0.927 | 0.900 |
| MCC | 0.625 | 0.693 | 0.652 |
| F1-score | 0.884 | 0.825 | 0.796 |
| Precision | 0.848 | 0.818 | 0.812 |
| Recall | 0.923 | 0.833 | 0.780 |
| Optimised threshold | 0.416 | 0.461 | 0.523 |

### External validation on ECBD with consensus prediction (Table 3)

| Metric | *S. aureus* | *E. coli* | *C. albicans* |
|---|---|---|---|
| Experimental actives / compounds | 925 / 100,280 | 61 / 100,890 | 151 / 100,769 |
| MCC | 0.059 | 0.051 | 0.050 |
| F1-score | 0.066 | 0.022 | 0.032 |
| Recall | 0.116 | 0.246 | 0.166 |
| Precision | 0.046 | 0.012 | 0.018 |
| Specificity | 0.978 | 0.987 | 0.986 |
| Enrichment over experimental hit-rate | **5.0×** (107 / 2,317) | **19.4×** (15 / 1,282) | **11.8×** (25 / 1,419) |

### Values recomputed from the released checkpoints

The files in [`reproducibility/`](reproducibility/) recompute the performance values from the released checkpoints (byte-identical to the checkpoints served by the web tool, MD5 in `webtool_checkpoint_md5.csv`), the released test split and the released ECBD predictions. Values in this repository are recomputed from the released checkpoints and data files, and the tables list the file that produced each number. Where a value differs slightly from the printed paper, this repository is the reference version.

Selected five-model ensembles on the held-out test split, at the optimised thresholds (`webtool_metrics_selected_ensemble.csv`):

| Metric | *S. aureus* | *E. coli* | *C. albicans* |
|---|---|---|---|
| ROC-AUC | 0.908 | 0.926 | 0.899 |
| MCC | 0.636 | 0.692 | 0.643 |
| F1-score | 0.860 | 0.825 | 0.793 |
| Precision | 0.823 | 0.817 | 0.799 |
| Recall | 0.900 | 0.833 | 0.787 |
| Optimised threshold | 0.416 | 0.461 | 0.523 |

ECBD, consensus prediction (all five models agree), from `ecbd_metrics_recomputed.csv`:

| Metric | *S. aureus* | *E. coli* | *C. albicans* |
|---|---|---|---|
| Experimental actives / compounds | 939 / 100,582 | 61 / 100,890 | 151 / 100,840 |
| Recall | 0.118 | 0.246 | 0.166 |
| Precision | 0.047 | 0.012 | 0.015 |
| Enrichment over experimental hit-rate | 5.1x (111 / 2,345) | 19.4x (15 / 1,282) | 10.2x (25 / 1,640) |

ECBD values are computed by running the five deployed checkpoints of each pathogen on the full curated ECBD sets (`ecbd_metrics_recomputed.csv`, with per-compound predictions in `ecbd_predictions_*.csv.gz`). *E. coli* reproduces the printed table exactly. For *C. albicans*, the deployed ensemble flags 1,640 compounds by consensus against 1,420 in the printed table, with the same 25 true positives, so the enrichment is 10.2x against 11.8x. Test-split differences are in the second or third decimal for *E. coli* and *C. albicans*. For *S. aureus*, the test-split F1 is 0.860 here against 0.884 printed, and the printed ECBD denominators (100,280 and 100,769 compounds for *S. aureus* and *C. albicans*) come from analysis files that also dropped 302 and 71 compounds flagged inconclusive, while the full curated sets are 100,582 and 100,840 compounds (the counts in Table 4). The recomputed table uses the full curated sets. The ensemble members, thresholds and compound sets used at each stage of the analysis can differ in this way. None of these differences changes the conclusions: all three models reach ROC-AUC of 0.90 to 0.93 and MCC of 0.64 to 0.69 on the held-out test split, and consensus prediction raises the ECBD hit rate by 5.1x, 19.4x and 10.2x,.

### Fragment counts (Table 4)

| Category | *S. aureus* | *E. coli* | *C. albicans* |
|---|---|---|---|
| Total fragments | 175,955 | 139,344 | 88,218 |
| In active compounds | 126,531 | 70,423 | 38,381 |
| In inactive compounds | 58,834 | 75,051 | 54,445 |
| **XAI fragments — positive contribution** | 13,291 | 8,086 | 4,525 |
| **XAI fragments — negative contribution** | 4,246 | 5,782 | 3,998 |
| **Selective for actives** | 2,262 | 522 | 1,218 |
| **Selective for inactives** | 381 | 161 | 219 |

## Fragment classification criteria

Each molecule is decomposed using a hierarchical Murcko decomposition (`ScaffoldGraph` + RDKit). Each fragment is masked individually and its contribution to the prediction logit is computed via SME, averaged over the 5-model ensemble, and Tanh-scaled to ±1.0.

| Class | Threshold |
|---|---|
| Positive (actives-driving) fragment | mean contribution score ≥ +0.1 |
| Negative (inactives-driving) fragment | mean contribution score ≤ −0.1 |

A fragment is then promoted to the **selective-fragment** list per pathogen if it occurs as a positive fragment in at least 5 true positives (consensus prediction; all 5 ensemble members predict active) for the *Selective for actives* set, or as a negative fragment in at least 5 true negatives for the *Selective for inactives* set.

## Repository structure

```
fragments_analysis/
├── README.md
├── requirements.txt
├── .gitignore
│
├── raw_data/                                 # XAI prediction CSVs (zipped)
│   ├── S_aureus_pred_class_murcko.csv.zip
│   ├── E_coli_pred_class_murcko.csv.zip
│   ├── C_albicans_pred_class_murcko.csv.zip
│   └── source_data/                          # Source activity data with MIC values
│
├── data/
│   ├── single_pathogen/                      # Selective-active and -inactive fragments per pathogen
│   │   ├── positive/   ({SA,EC,CA}_specific_positive_{scaffolds,substitutents}.csv)
│   │   └── negative/   ({SA,EC,CA}_specific_negative_{scaffolds,substitutents}.csv)
│   ├── dual_pathogen/                        # Pairwise selective fragments (SA+EC, SA+CA, EC+CA)
│   │   ├── positive/
│   │   └── negative/
│   ├── pan_pathogen/                         # Fragments active across all three pathogens
│   │   ├── positive/
│   │   └── negative/
│   ├── manuscript/                           # Compound exemplars used in the figures
│   └── supplementary/                        # SI fragment tables (combined positive/negative)
│
├── sql/                                      # PostgreSQL extraction queries
│   ├── single_pathogen/                      # Per-pathogen selective fragment queries
│   ├── dual_pathogen/                        # Pairwise selective fragment queries
│   ├── pan_pathogen/                         # Three-pathogen selective fragment queries
│   ├── fragment_table.sql                    # Table 4 counts
│   ├── table1_counts_no_support_threshold.sql
│   ├── consensus_prediction_breakdown.sql    # 5-model consensus breakdown
│   ├── xai_filter_combination_analysis.sql   # XAI filter decomposition
│   ├── sa_xai_filter_full_analysis.sql
│   ├── exemplar_compounds.sql, exemplar_compounds_all_pathogens.sql
│   ├── figure6_compound_substituent_analysis.sql, figure6_conversion_detail_tables.sql
│   └── verify_*.sql
│
├── scripts/
│   ├── analysis/                             # Fragment analysis
│   │   ├── fragment_analysis.py
│   │   ├── exemplar_fragment_analysis.py
│   │   ├── analyze_exemplars.py
│   │   ├── error_transition_analysis.py      # XAI vs. AI filter error transitions
│   │   ├── xai_filter_without_unanimous.py   # XAI filter decomposition
│   │   ├── xai_threshold_decomposition.py
│   │   ├── total_dataset_baseline_comparison.py
│   │   └── positive_negative_statistical_comparison.py
│   ├── extraction/                           # Fragment and exemplar extractors
│   │   ├── comprehensive_fragment_extractor.py
│   │   ├── extract_exemplar_compounds.py
│   │   ├── extract_representative_fragments.py
│   │   └── final_fragment_extractor.py
│   └── visualization/                        # Figure generators
│       ├── exemplar_compound_fragment_images.py
│       ├── dual_triple_exemplar_fragment_images.py
│       ├── create_figure2_flowchart.py
│       └── figure6_exemplar_layout.py
│
└── figures/                                  # Publication figures
    ├── Figure1A_UMAP_{no,with}_counts.png    # Figure 1A — CO-ADD vs. ChEMBL UMAP
    ├── Figure1_AB_{no,with}_counts.png       # Figure 1 panel (A: UMAP, B: Venn)
    ├── Figure2A_shared_coords.png            # Figure 2A — Training vs. ECBD UMAP
    ├── Figure2_flowchart.{png,pdf}           # Methods flowchart
    ├── attribution_distributions/            # Per-pathogen attribution score distributions
    ├── umap/                                 # Figure 5/6 fragment UMAPs, ECBD validation, exemplar attribution panels
    ├── exemplar_fragments/                   # Compound fragment colour maps
    └── molecular_structures/                 # Exemplar 2D structures
```

The SQL queries in `sql/` together with the zipped raw prediction CSVs in `raw_data/` are sufficient to reproduce the selective-fragment lists in `data/`, the supplementary tables in `data/supplementary/`, and the figures in `figures/`. HPC-only generation code for the large UMAP and Tanimoto-overlap embeddings is kept outside this repository.

## Raw data schema

The raw prediction files (`*_pred_class_murcko.csv`, zipped) have one row per compound and the following key columns:

| Column | Description |
|---|---|
| `COMPOUND_ID` | CO-ADD or ChEMBL compound identifier |
| `SMILES` | Standardised molecular structure |
| `ensemble_prediction` | Mean predicted activity probability across the 5-model ensemble (0–1) |
| `prediction` | Binary class assignment (0 = inactive, 1 = active) |
| `prediction_std` | Standard deviation across the 5 models |
| `murcko_substructure_X_smiles` | SMILES of scaffold *X* from the hierarchical Murcko decomposition |
| `murcko_substructure_X_attribution` | SME attribution score for scaffold *X*, Tanh-scaled to ±1.0 |
| `murcko_substituent_X_Y_smiles` | SMILES of substituent *Y* attached to scaffold *X* |
| `murcko_substituent_X_Y_attribution` | SME attribution score for that substituent |

## Requirements

```
pandas>=1.5.0
numpy>=1.21.0
scipy>=1.9.0
matplotlib>=3.5.0
seaborn>=0.12.0
rdkit>=2022.09.1
statsmodels>=0.13.0
umap-learn>=0.5.0
psycopg2-binary>=2.9.0   # for PostgreSQL extraction queries
```

```bash
pip install -r requirements.txt
```

## Citation

> **Fragment-Based Explainable AI for Pathogen-Selective Antimicrobial Drug Design**
>
> Abdulmujeeb T. Onawole<sup>1</sup>, Mark A.T. Blaskovich<sup>1,2</sup>, Johannes Zuegg<sup>1,*</sup>
>
> <sup>1</sup>Centre for Superbug Solutions, Institute for Molecular Bioscience, The University of Queensland, Brisbane, QLD, Australia.
> <sup>2</sup>ARC Centre for Agricultural and Environmental Solutions to Antimicrobial Resistance, Institute for Molecular Bioscience, The University of Queensland, Brisbane, QLD, Australia.

Published as: Abdulmujeeb T. Onawole, Mark A. T. Blaskovich, Johannes Zuegg; Fragment-Based Explainable AI for Pathogen-Selective Antimicrobial Drug Design. ACS Infect. Dis. 2026; https://doi.org/10.1021/acsinfecdis.6c00325

## License

MIT License

## Contact

- Abdulmujeeb T. Onawole, Centre for Superbug Solutions, The University of Queensland.
- Johannes Zuegg (corresponding author), Centre for Superbug Solutions, The University of Queensland.
