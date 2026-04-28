"""
Task 1C: Positive vs Negative Fragment Statistical Comparison (Per Pathogen)
============================================================================
Computes Cohen's d effect sizes and Mann-Whitney U tests for positive vs negative
fragments WITHIN each pathogen. This verifies whether the same properties that
distinguish between pathogens also distinguish active-promoting from inactive-promoting
fragments within each pathogen.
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

# Paths
BASE_DIR = Path(r"C:\Users\uqaonawo\OneDrive - The University of Queensland\Desktop\fragments_analysis")
POS_DIR = BASE_DIR / "data" / "single_pathogen" / "positive"
NEG_DIR = BASE_DIR / "data" / "single_pathogen" / "negative"
OUTPUT_DIR = BASE_DIR / "results" / "statistics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROPERTIES = ['MW', 'LogP', 'TPSA', 'HBD', 'HBA', 'RotBonds', 'Rings', 'Fsp3']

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


def load_and_calc_properties(directory, scaffold_file, sub_file):
    """Load fragment CSVs and calculate properties from SMILES."""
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
    props = combined['SMILES'].apply(calculate_properties)
    valid = props.dropna()
    if len(valid) == 0:
        return pd.DataFrame()
    return pd.DataFrame(valid.tolist(), index=valid.index)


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


def main():
    results = []
    all_p_values = []

    print("=" * 70)
    print("POSITIVE vs NEGATIVE Fragment Statistical Comparison (Per Pathogen)")
    print("=" * 70)

    for pathogen, files in PATHOGENS.items():
        print(f"\n--- {pathogen} ---")

        # Load positive fragments
        pos_props = load_and_calc_properties(POS_DIR, files['pos_scaffolds'], files['pos_subs'])
        print(f"  Positive fragments with properties: {len(pos_props)}")

        # Load negative fragments
        neg_props = load_and_calc_properties(NEG_DIR, files['neg_scaffolds'], files['neg_subs'])
        print(f"  Negative fragments with properties: {len(neg_props)}")

        if len(pos_props) == 0 or len(neg_props) == 0:
            print(f"  SKIPPING {pathogen}: insufficient data")
            continue

        for prop in PROPERTIES:
            if prop not in pos_props.columns or prop not in neg_props.columns:
                continue
            pos_vals = pos_props[prop].dropna().values
            neg_vals = neg_props[prop].dropna().values

            d = cohens_d(pos_vals, neg_vals)
            u_stat, p_val = stats.mannwhitneyu(pos_vals, neg_vals, alternative='two-sided')
            all_p_values.append(p_val)

            results.append({
                'Pathogen': pathogen,
                'Property': prop,
                'Positive_Mean': np.mean(pos_vals),
                'Positive_SD': np.std(pos_vals, ddof=1),
                'Positive_N': len(pos_vals),
                'Negative_Mean': np.mean(neg_vals),
                'Negative_SD': np.std(neg_vals, ddof=1),
                'Negative_N': len(neg_vals),
                'Cohens_d': round(d, 4),
                'Effect_Size': effect_size_category(d),
                'Direction': 'Pos > Neg' if d > 0 else 'Neg > Pos',
                'U_Statistic': u_stat,
                'p_value': p_val,
            })

    # Apply FDR correction across all tests
    if all_p_values:
        corrected = benjamini_hochberg(all_p_values)
        for i, row in enumerate(results):
            row['p_corrected'] = corrected[i]
            row['Significant'] = corrected[i] < 0.05
            row['Practically_Significant'] = abs(row['Cohens_d']) >= 0.3

    df_results = pd.DataFrame(results)

    # Save full results
    output_file = OUTPUT_DIR / "positive_negative_per_pathogen_statistical_comparison.csv"
    df_results.to_csv(output_file, index=False)
    print(f"\nResults saved to: {output_file}")

    # Print summary table
    print("\n" + "=" * 70)
    print("SUMMARY: Practically Significant Differences (|Cohen's d| >= 0.3)")
    print("=" * 70)
    sig = df_results[df_results['Practically_Significant'] == True]
    if len(sig) > 0:
        for _, row in sig.iterrows():
            stat_sig = "***" if row['p_corrected'] < 0.001 else "**" if row['p_corrected'] < 0.01 else "*" if row['p_corrected'] < 0.05 else "ns"
            print(f"  {row['Pathogen']:3s} | {row['Property']:8s} | d={row['Cohens_d']:+.3f} ({row['Effect_Size']:10s}) | "
                  f"Pos: {row['Positive_Mean']:.2f}±{row['Positive_SD']:.2f} vs Neg: {row['Negative_Mean']:.2f}±{row['Negative_SD']:.2f} | {stat_sig}")
    else:
        print("  No practically significant differences found.")

    # Print full table for all pathogens
    print("\n" + "=" * 70)
    print("FULL RESULTS TABLE")
    print("=" * 70)
    for pathogen in ['SA', 'EC', 'CA']:
        sub = df_results[df_results['Pathogen'] == pathogen]
        if len(sub) == 0:
            continue
        print(f"\n  {pathogen}:")
        for _, row in sub.iterrows():
            marker = " ***" if row.get('Practically_Significant') and row.get('Significant') else ""
            print(f"    {row['Property']:8s} | d={row['Cohens_d']:+.4f} ({row['Effect_Size']:10s}) | "
                  f"Pos={row['Positive_Mean']:.2f} Neg={row['Negative_Mean']:.2f}{marker}")

    return df_results


if __name__ == "__main__":
    main()
