"""
Total Dataset Baseline Comparison Analysis
===========================================
Extracts ALL unique Murcko fragments from the full dataset (no XAI filtering),
calculates physicochemical properties, and statistically compares against
XAI-selected positive/negative fragments per pathogen.

This demonstrates that XAI attribution scores provide directional selectivity
information beyond what standard Murcko decomposition alone gives you.

Output: results/statistics/total_dataset_baseline_comparison.csv
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
except ImportError:
    raise ImportError("RDKit is required for this script")

# ============================================================
# PATHS
# ============================================================
BASE_DIR = Path(r"C:\Users\uqaonawo\OneDrive - The University of Queensland\Desktop\fragments_analysis")
RAW_DIR = BASE_DIR / "raw_data"
POS_DIR = BASE_DIR / "data" / "single_pathogen" / "positive"
NEG_DIR = BASE_DIR / "data" / "single_pathogen" / "negative"
OUTPUT_DIR = BASE_DIR / "results" / "statistics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROPERTIES = ['MW', 'LogP', 'TPSA', 'HBD', 'HBA', 'RotBonds', 'Rings', 'Fsp3']

RAW_FILES = {
    'SA': RAW_DIR / 'S_aureus_pred_class_murcko.csv',
    'EC': RAW_DIR / 'E_coli_pred_class_murcko.csv',
    'CA': RAW_DIR / 'C_albicans_pred_class_murcko.csv',
}

PATHOGENS = {
    'SA': {'pos_scaffolds': 'SA_specific_positive_scaffolds.csv',
           'pos_subs': 'SA_specific_positive_substitutents.csv',
           'neg_scaffolds': 'SA_specific_negative_scaffolds.csv',
           'neg_subs': 'SA_specific_negative_substitutents.csv'},
    'EC': {'pos_scaffolds': 'EC_specific_positive_scaffolds.csv',
           'pos_subs': 'EC_specific_positive_substitutents.csv',
           'neg_scaffolds': 'EC_specific_negative_scaffolds.csv',
           'neg_subs': 'EC_specific_negative_substitutents.csv'},
    'CA': {'pos_scaffolds': 'CA_specific_positive_scaffolds.csv',
           'pos_subs': 'CA_specific_positive_substitutents.csv',
           'neg_scaffolds': 'CA_specific_negative_scaffolds.csv',
           'neg_subs': 'CA_specific_negative_substitutents.csv'},
}


# ============================================================
# PROPERTY CALCULATION (matches existing scripts)
# ============================================================
def calculate_properties(smiles):
    """Calculate 8 physicochemical properties from SMILES."""
    if pd.isna(smiles):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return {
            'MW': Descriptors.MolWt(mol),
            'LogP': Descriptors.MolLogP(mol),
            'TPSA': rdMolDescriptors.CalcTPSA(mol),
            'HBD': rdMolDescriptors.CalcNumHBD(mol),
            'HBA': rdMolDescriptors.CalcNumHBA(mol),
            'RotBonds': rdMolDescriptors.CalcNumRotatableBonds(mol),
            'Rings': rdMolDescriptors.CalcNumRings(mol),
            'Fsp3': rdMolDescriptors.CalcFractionCSP3(mol)
        }
    except Exception:
        return None


def cohens_d(group1, group2):
    """Calculate Cohen's d effect size (pooled SD)."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def effect_size_category(d):
    """Categorize Cohen's d."""
    d_abs = abs(d)
    if d_abs < 0.2:
        return 'negligible'
    elif d_abs < 0.5:
        return 'small'
    elif d_abs < 0.8:
        return 'medium'
    else:
        return 'large'


def benjamini_hochberg(p_values):
    """Apply Benjamini-Hochberg FDR correction."""
    n = len(p_values)
    if n == 0:
        return []
    sorted_indices = np.argsort(p_values)
    sorted_pvals = np.array(p_values)[sorted_indices]
    corrected = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if i == n - 1:
            corrected[i] = sorted_pvals[i]
        else:
            corrected[i] = min(corrected[i + 1], sorted_pvals[i] * n / (i + 1))
    result = np.zeros(n)
    result[sorted_indices] = corrected
    return result.tolist()


# ============================================================
# DATA LOADING
# ============================================================
def extract_baseline_fragments(csv_path):
    """Extract all unique Murcko fragment SMILES from a raw dataset.

    Reads only the SMILES columns (murcko_substructure_*_smiles and
    murcko_substituent_*_smiles) to minimize memory usage.
    """
    # Read header to identify SMILES columns
    header = pd.read_csv(csv_path, nrows=0)
    smiles_cols = [c for c in header.columns
                   if c.endswith('_smiles') and ('substructure' in c or 'substituent' in c)]

    print(f"  Reading {len(smiles_cols)} fragment SMILES columns from {csv_path.name}...")

    # Read only fragment SMILES columns
    df = pd.read_csv(csv_path, usecols=smiles_cols)
    print(f"  Loaded {len(df)} compounds")

    # Stack all SMILES into single series, drop NaN, deduplicate
    all_smiles = df.values.flatten()
    all_smiles = pd.Series(all_smiles).dropna().unique()

    # Filter out empty strings
    all_smiles = [s for s in all_smiles if isinstance(s, str) and len(s.strip()) > 0]

    print(f"  Unique fragment SMILES: {len(all_smiles)}")
    return all_smiles


def load_xai_fragments(directory, scaffold_file, sub_file):
    """Load XAI-selected fragment CSVs and return unique SMILES list."""
    frames = []
    for fname in [scaffold_file, sub_file]:
        fpath = directory / fname
        if fpath.exists():
            df = pd.read_csv(fpath)
            smiles_col = 'fragment_smiles' if 'fragment_smiles' in df.columns else None
            if smiles_col is None:
                for c in df.columns:
                    if 'smiles' in c.lower():
                        smiles_col = c
                        break
            if smiles_col:
                frames.append(df[[smiles_col]].rename(columns={smiles_col: 'SMILES'}))
        else:
            print(f"  WARNING: {fpath} not found")
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset='SMILES')
    return combined


def calculate_properties_batch(smiles_list, label=""):
    """Calculate properties for a list of SMILES, return DataFrame."""
    print(f"  Calculating properties for {len(smiles_list)} {label} fragments...")
    props_list = []
    failed = 0
    for s in smiles_list:
        p = calculate_properties(s)
        if p is not None:
            props_list.append(p)
        else:
            failed += 1
    if failed > 0:
        print(f"    ({failed} failed RDKit parsing)")
    df = pd.DataFrame(props_list)
    print(f"    Valid: {len(df)}")
    return df


# ============================================================
# MAIN
# ============================================================
def main():
    results = []
    all_p_values = []
    baseline_stats_per_pathogen = {}

    print("=" * 70)
    print("TOTAL DATASET BASELINE vs XAI FRAGMENT COMPARISON")
    print("=" * 70)

    for pathogen, files in PATHOGENS.items():
        print(f"\n{'='*50}")
        print(f"  PATHOGEN: {pathogen}")
        print(f"{'='*50}")

        # 1. Extract baseline fragments from full dataset
        raw_path = RAW_FILES[pathogen]
        baseline_smiles = extract_baseline_fragments(raw_path)
        baseline_props = calculate_properties_batch(baseline_smiles, "baseline")

        # Store baseline stats for visualization script
        baseline_stats = {}
        for prop in PROPERTIES:
            vals = baseline_props[prop].dropna()
            baseline_stats[prop] = {
                'mean': float(np.mean(vals)),
                'sd': float(np.std(vals, ddof=1)),
                'n': int(len(vals))
            }
        baseline_stats_per_pathogen[pathogen] = baseline_stats

        # 2. Load XAI positive fragments
        pos_df = load_xai_fragments(POS_DIR, files['pos_scaffolds'], files['pos_subs'])
        if len(pos_df) > 0:
            pos_props = calculate_properties_batch(pos_df['SMILES'].tolist(), "XAI-positive")
        else:
            pos_props = pd.DataFrame()

        # 3. Load XAI negative fragments
        neg_df = load_xai_fragments(NEG_DIR, files['neg_scaffolds'], files['neg_subs'])
        if len(neg_df) > 0:
            neg_props = calculate_properties_batch(neg_df['SMILES'].tolist(), "XAI-negative")
        else:
            neg_props = pd.DataFrame()

        print(f"\n  Summary: Baseline={len(baseline_props)}, "
              f"XAI-Pos={len(pos_props)}, XAI-Neg={len(neg_props)}")

        # 4. Statistical comparisons
        comparisons = [
            ('Baseline_vs_Positive', baseline_props, pos_props),
            ('Baseline_vs_Negative', baseline_props, neg_props),
            ('Positive_vs_Negative', pos_props, neg_props),
        ]

        for comp_name, group1_df, group2_df in comparisons:
            if len(group1_df) == 0 or len(group2_df) == 0:
                print(f"  SKIPPING {comp_name}: insufficient data")
                continue

            for prop in PROPERTIES:
                g1 = group1_df[prop].dropna().values
                g2 = group2_df[prop].dropna().values

                if len(g1) < 2 or len(g2) < 2:
                    continue

                d = cohens_d(g1, g2)
                u_stat, p_val = stats.mannwhitneyu(g1, g2, alternative='two-sided')
                all_p_values.append(p_val)

                results.append({
                    'Pathogen': pathogen,
                    'Comparison': comp_name,
                    'Property': prop,
                    'Group1_Mean': np.mean(g1),
                    'Group1_SD': np.std(g1, ddof=1),
                    'Group1_N': len(g1),
                    'Group2_Mean': np.mean(g2),
                    'Group2_SD': np.std(g2, ddof=1),
                    'Group2_N': len(g2),
                    'Cohens_d': round(d, 4),
                    'Effect_Size': effect_size_category(d),
                    'U_Statistic': u_stat,
                    'p_value': p_val,
                })

    # Apply FDR correction
    if all_p_values:
        corrected = benjamini_hochberg(all_p_values)
        for i, row in enumerate(results):
            row['p_corrected'] = corrected[i]
            row['Significant'] = corrected[i] < 0.05
            row['Practically_Significant'] = abs(row['Cohens_d']) >= 0.3

    df_results = pd.DataFrame(results)

    # Save results
    output_file = OUTPUT_DIR / "total_dataset_baseline_comparison.csv"
    df_results.to_csv(output_file, index=False)
    print(f"\n\nResults saved to: {output_file}")

    # Also save baseline stats as separate CSV for the visualization script
    baseline_rows = []
    for pathogen, prop_stats in baseline_stats_per_pathogen.items():
        for prop, s in prop_stats.items():
            baseline_rows.append({
                'Pathogen': pathogen,
                'Property': prop,
                'Baseline_Mean': s['mean'],
                'Baseline_SD': s['sd'],
                'Baseline_N': s['n'],
            })
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_file = OUTPUT_DIR / "total_dataset_baseline_stats.csv"
    baseline_df.to_csv(baseline_file, index=False)
    print(f"Baseline stats saved to: {baseline_file}")

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY: Key Effect Sizes for Manuscript")
    print("=" * 70)

    for pathogen in ['SA', 'EC', 'CA']:
        print(f"\n  --- {pathogen} ---")
        sub = df_results[(df_results['Pathogen'] == pathogen)]

        # Baseline vs Positive (main story)
        bvp = sub[sub['Comparison'] == 'Baseline_vs_Positive']
        if len(bvp) > 0:
            print(f"  Baseline vs XAI-Positive:")
            for _, row in bvp.iterrows():
                marker = ""
                if row.get('Practically_Significant') and row.get('Significant'):
                    marker = " ***"
                elif row.get('Practically_Significant'):
                    marker = " (practical)"
                print(f"    {row['Property']:8s} | d={row['Cohens_d']:+.3f} ({row['Effect_Size']:10s}) | "
                      f"Base={row['Group1_Mean']:.2f} vs Pos={row['Group2_Mean']:.2f}{marker}")

        # Baseline vs Negative
        bvn = sub[sub['Comparison'] == 'Baseline_vs_Negative']
        if len(bvn) > 0:
            print(f"  Baseline vs XAI-Negative:")
            for _, row in bvn.iterrows():
                marker = ""
                if row.get('Practically_Significant') and row.get('Significant'):
                    marker = " ***"
                print(f"    {row['Property']:8s} | d={row['Cohens_d']:+.3f} ({row['Effect_Size']:10s}) | "
                      f"Base={row['Group1_Mean']:.2f} vs Neg={row['Group2_Mean']:.2f}{marker}")

    # Print counts summary
    print("\n" + "=" * 70)
    print("FRAGMENT COUNTS (Baseline >> XAI = confirms selectivity)")
    print("=" * 70)
    for pathogen in ['SA', 'EC', 'CA']:
        bs = baseline_stats_per_pathogen.get(pathogen, {})
        if bs:
            n_base = bs[PROPERTIES[0]]['n']
            sub = df_results[(df_results['Pathogen'] == pathogen) &
                             (df_results['Comparison'] == 'Baseline_vs_Positive')]
            if len(sub) > 0:
                n_pos = int(sub.iloc[0]['Group2_N'])
                sub_neg = df_results[(df_results['Pathogen'] == pathogen) &
                                     (df_results['Comparison'] == 'Baseline_vs_Negative')]
                n_neg = int(sub_neg.iloc[0]['Group2_N']) if len(sub_neg) > 0 else 0
                print(f"  {pathogen}: Baseline={n_base:,} | XAI-Pos={n_pos:,} | XAI-Neg={n_neg:,}")

    return df_results


if __name__ == "__main__":
    main()
