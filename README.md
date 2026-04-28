# Fragment-Based Explainable AI for Pathogen-Selective Antimicrobial Drug Design

**Data analysis repository**

## Overview

This repository contains the data analysis pipeline, extracted fragment datasets, and figure-generating code for the manuscript *"Fragment-Based Explainable AI for Pathogen-Selective Antimicrobial Drug Design"* submitted to ACS Infectious Diseases. The work decomposes molecular predictions from per-pathogen Relational Graph Convolutional Network (R-GCN) models into per-fragment contribution scores using Substructure Mask Explanation (SME), then extracts pathogen-selective scaffolds and substituents for three pathogen classes:

- **S. aureus** (Gram-positive bacteria)
- **E. coli** (Gram-negative bacteria)
- **C. albicans** (yeast)

External validation is performed on ~100,000 high-throughput screening compounds from the European Chemical Biology Database (ECBD).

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
├── sql/                                      # PostgreSQL extraction queries (source of truth)
│   ├── single_pathogen/
│   ├── dual_pathogen/
│   ├── pan_pathogen/
│   ├── fragment_table_v20{,_complete}.sql    # Table 4 counts
│   ├── table1_counts_no_support_threshold.sql
│   ├── table5_sa_internal_consensus.sql
│   ├── xai_filter_combination_analysis.sql
│   ├── sa_xai_filter_full_analysis.sql
│   ├── perfect_exemplars_v26.sql, extract_perfect_exemplars_v26{,_fast}.sql
│   ├── exemplar_compounds_all_pathogens.sql
│   ├── figure6_compound_substituent_analysis.sql, figure6_conversion_detail_tables.sql
│   └── verify_*.sql
│
├── scripts/
│   ├── analysis/                             # Local analysis utilities
│   │   ├── fragment_analysis.py
│   │   ├── exemplar_fragment_analysis.py
│   │   ├── analyze_exemplars.py
│   │   ├── error_transition_analysis.py      # XAI vs. AI filter error transitions
│   │   ├── xai_filter_without_unanimous.py   # XAI filter decomposition
│   │   ├── xai_threshold_decomposition.py
│   │   ├── total_dataset_baseline_comparison.py
│   │   ├── positive_negative_statistical_comparison.py
│   │   ├── check_ecbd_columns.py
│   │   ├── explore_database_schema.py
│   │   └── mine_conversion_pairs.py
│   ├── extraction/                           # Fragment and exemplar extractors
│   │   ├── comprehensive_fragment_extractor.py
│   │   ├── extract_exemplar_compounds.py
│   │   ├── extract_representative_fragments.py
│   │   └── final_fragment_extractor.py
│   └── visualization/                        # Figure generators
│       ├── exemplar_compound_fragment_images.py
│       ├── dual_triple_exemplar_fragment_images.py
│       ├── create_figure2_flowchart.py
│       ├── generate_flowchart.py
│       ├── figure6_exemplar_layout.py
│       ├── fix_figures_3_4.py
│       ├── generate_new_figures.py
│       └── regenerate_overlay_80_percent.py
│
└── figures/                                  # Publication figures
    ├── Figure1A_UMAP_{no,with}_counts_v29.png      # Figure 1A — CO-ADD vs. ChEMBL UMAP
    ├── Figure1_AB_{no,with}_counts_v29.png         # Figure 1 panel (A: UMAP, B: Venn)
    ├── Figure2A_shared_coords.png                  # Figure 2A — Training vs. ECBD UMAP
    ├── Figure2_flowchart.{png,pdf}                 # Methods flowchart
    ├── attribution_distributions/                  # Per-pathogen attribution score distributions
    ├── umap_v20/                                   # Figure 5/6 fragment UMAPs and ECBD validation
    ├── exemplar_fragments/                         # Compound fragment colour maps
    └── molecular_structures/                       # Exemplar 2D structures
```

Note: HPC-only scripts and large intermediate UMAP/Tanimoto outputs are excluded from this repository. The relevant SQL queries and local plotting scripts in `scripts/` together with the `raw_data/` zipped CSVs are sufficient to reproduce all of the published tables and figures.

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

## License

MIT License

## Contact

- Abdulmujeeb T. Onawole, Centre for Superbug Solutions, The University of Queensland.
- Johannes Zuegg (corresponding author), Centre for Superbug Solutions, The University of Queensland.
