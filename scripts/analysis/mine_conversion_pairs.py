"""
Mine for Gram-positive → Gram-negative conversion pairs using compound-level data.

Strategy:
1. Load SA and EC raw data with experimental activity labels
2. Find compounds tested against BOTH pathogens (intersectional set)
3. Among those, find SA-active + EC-inactive compounds AND SA+EC dual-active compounds
4. For pairs sharing the same Murcko scaffold, identify the substituent differences
5. These are experimentally validated conversion pairs

Output:
- conversion_pairs_experimental.csv: Compound pairs with shared scaffolds, different spectrum
- conversion_mining_summary.txt: Summary statistics
"""
import sys
import io
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

BASE = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = BASE / 'results' / 'conversion_analysis'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Load compound-level data ──────────────────────────────────────────────
print("Loading raw data...")
# SA has PROCESSED_SMILES and MOL_WT; EC has standardized_smiles and molecular_weight
sa_raw = pd.read_csv(BASE / 'raw_data' / 'source_data' / 'S_aureus_raw_data.csv',
                      usecols=['COMPOUND_ID', 'PROCESSED_SMILES', 'TARGET', 'MIC_ug_ml',
                               'MOL_WT', 'alogp', 'psa', 'hba', 'hbd'])
ec_raw = pd.read_csv(BASE / 'raw_data' / 'source_data' / 'E_coli_raw_data.csv',
                      usecols=['COMPOUND_ID', 'standardized_smiles', 'TARGET', 'MIC_ug_ml',
                               'molecular_weight', 'alogp', 'psa', 'hba', 'hbd'])
# Normalize column names
ec_raw = ec_raw.rename(columns={'standardized_smiles': 'PROCESSED_SMILES', 'molecular_weight': 'MOL_WT'})

# Deduplicate on COMPOUND_ID (keep first)
sa_raw = sa_raw.drop_duplicates(subset='COMPOUND_ID', keep='first')
ec_raw = ec_raw.drop_duplicates(subset='COMPOUND_ID', keep='first')

print(f"SA compounds: {len(sa_raw)} (active: {sa_raw['TARGET'].sum()})")
print(f"EC compounds: {len(ec_raw)} (active: {ec_raw['TARGET'].sum()})")

# ── Find intersectional compounds ─────────────────────────────────────────
shared_ids = set(sa_raw['COMPOUND_ID']) & set(ec_raw['COMPOUND_ID'])
print(f"\nCompounds tested against BOTH SA and EC: {len(shared_ids)}")

sa_shared = sa_raw[sa_raw['COMPOUND_ID'].isin(shared_ids)].set_index('COMPOUND_ID')
ec_shared = ec_raw[ec_raw['COMPOUND_ID'].isin(shared_ids)].set_index('COMPOUND_ID')

# Classify activity spectrum for each compound
combined = pd.DataFrame(index=list(shared_ids))
combined['sa_active'] = sa_shared.loc[combined.index, 'TARGET'].values
combined['ec_active'] = ec_shared.loc[combined.index, 'TARGET'].values
combined['sa_mic'] = sa_shared.loc[combined.index, 'MIC_ug_ml'].values
combined['ec_mic'] = ec_shared.loc[combined.index, 'MIC_ug_ml'].values
combined['smiles'] = sa_shared.loc[combined.index, 'PROCESSED_SMILES'].values
combined['alogp'] = sa_shared.loc[combined.index, 'alogp'].values
combined['psa'] = sa_shared.loc[combined.index, 'psa'].values
combined['hbd'] = sa_shared.loc[combined.index, 'hbd'].values
combined['hba'] = sa_shared.loc[combined.index, 'hba'].values
combined['mol_wt'] = sa_shared.loc[combined.index, 'MOL_WT'].values

# Spectrum categories
combined['spectrum'] = 'Inactive'
combined.loc[(combined['sa_active']==1) & (combined['ec_active']==0), 'spectrum'] = 'SA-only'
combined.loc[(combined['sa_active']==0) & (combined['ec_active']==1), 'spectrum'] = 'EC-only'
combined.loc[(combined['sa_active']==1) & (combined['ec_active']==1), 'spectrum'] = 'Dual (SA+EC)'

print(f"\nSpectrum distribution (intersectional set):")
print(combined['spectrum'].value_counts().to_string())

# ── Load Murcko decomposition for these compounds ─────────────────────────
print("\nLoading Murcko decompositions...")

# Read just the header to get column names, then load only what we need
with open(BASE / 'raw_data' / 'S_aureus_pred_class_murcko.csv', 'r') as f:
    header = f.readline().strip().split(',')
frag_smiles_cols = [c for c in header if c.startswith('murcko_substructure_') and c.endswith('_smiles')]
use_cols = ['COMPOUND_ID'] + frag_smiles_cols
print(f"Fragment SMILES columns: {len(frag_smiles_cols)}")
print(f"Loading {len(use_cols)} columns (skipping {len(header) - len(use_cols)} attribution/other columns)...")

sa_murcko = pd.read_csv(BASE / 'raw_data' / 'S_aureus_pred_class_murcko.csv',
                         usecols=use_cols, low_memory=False)
sa_murcko = sa_murcko[sa_murcko['COMPOUND_ID'].isin(shared_ids)]
print(f"Loaded {len(sa_murcko)} intersectional compounds")

# Build compound → set of scaffolds mapping
compound_scaffolds = {}
for _, row in sa_murcko.iterrows():
    cid = row['COMPOUND_ID']
    scaffolds = set()
    for col in frag_smiles_cols:
        val = row[col]
        if pd.notna(val) and val.strip():
            scaffolds.add(val.strip())
    compound_scaffolds[cid] = scaffolds

print(f"Compounds with scaffold data: {len(compound_scaffolds)}")

# ── Find conversion pairs ─────────────────────────────────────────────────
print("\nMining conversion pairs...")

# Get SA-only and Dual compounds
sa_only_cids = set(combined[combined['spectrum'] == 'SA-only'].index) & set(compound_scaffolds.keys())
dual_cids = set(combined[combined['spectrum'] == 'Dual (SA+EC)'].index) & set(compound_scaffolds.keys())
ec_only_cids = set(combined[combined['spectrum'] == 'EC-only'].index) & set(compound_scaffolds.keys())

print(f"SA-only compounds with scaffolds: {len(sa_only_cids)}")
print(f"Dual (SA+EC) compounds with scaffolds: {len(dual_cids)}")
print(f"EC-only compounds with scaffolds: {len(ec_only_cids)}")

# Build scaffold → compound mapping for each group
scaffold_to_sa_only = defaultdict(set)
for cid in sa_only_cids:
    for scaffold in compound_scaffolds[cid]:
        scaffold_to_sa_only[scaffold].add(cid)

scaffold_to_dual = defaultdict(set)
for cid in dual_cids:
    for scaffold in compound_scaffolds[cid]:
        scaffold_to_dual[scaffold].add(cid)

scaffold_to_ec_only = defaultdict(set)
for cid in ec_only_cids:
    for scaffold in compound_scaffolds[cid]:
        scaffold_to_ec_only[scaffold].add(cid)

# Find scaffolds that bridge SA-only → Dual or SA-only → EC-only
bridge_scaffolds_dual = set(scaffold_to_sa_only.keys()) & set(scaffold_to_dual.keys())
bridge_scaffolds_ec = set(scaffold_to_sa_only.keys()) & set(scaffold_to_ec_only.keys())

print(f"\nScaffolds bridging SA-only ↔ Dual (SA+EC): {len(bridge_scaffolds_dual)}")
print(f"Scaffolds bridging SA-only ↔ EC-only: {len(bridge_scaffolds_ec)}")

# ── Build conversion pair table ───────────────────────────────────────────
pairs = []

for scaffold in bridge_scaffolds_dual:
    sa_compounds = scaffold_to_sa_only[scaffold]
    dual_compounds = scaffold_to_dual[scaffold]

    for sa_cid in sa_compounds:
        sa_info = combined.loc[sa_cid]
        for dual_cid in dual_compounds:
            dual_info = combined.loc[dual_cid]
            pairs.append({
                'scaffold_smiles': scaffold,
                'sa_only_id': sa_cid,
                'sa_only_smiles': sa_info['smiles'],
                'sa_only_sa_mic': sa_info['sa_mic'],
                'sa_only_ec_mic': sa_info['ec_mic'],
                'sa_only_logp': sa_info['alogp'],
                'sa_only_tpsa': sa_info['psa'],
                'sa_only_hbd': sa_info['hbd'],
                'sa_only_hba': sa_info['hba'],
                'dual_id': dual_cid,
                'dual_smiles': dual_info['smiles'],
                'dual_sa_mic': dual_info['sa_mic'],
                'dual_ec_mic': dual_info['ec_mic'],
                'dual_logp': dual_info['alogp'],
                'dual_tpsa': dual_info['psa'],
                'dual_hbd': dual_info['hbd'],
                'dual_hba': dual_info['hba'],
                'conversion_type': 'SA-only → Dual (SA+EC)',
                'delta_logp': dual_info['alogp'] - sa_info['alogp'],
                'delta_tpsa': dual_info['psa'] - sa_info['psa'],
                'delta_hbd': dual_info['hbd'] - sa_info['hbd'],
            })

for scaffold in bridge_scaffolds_ec:
    sa_compounds = scaffold_to_sa_only[scaffold]
    ec_compounds = scaffold_to_ec_only[scaffold]

    for sa_cid in sa_compounds:
        sa_info = combined.loc[sa_cid]
        for ec_cid in ec_compounds:
            ec_info = combined.loc[ec_cid]
            pairs.append({
                'scaffold_smiles': scaffold,
                'sa_only_id': sa_cid,
                'sa_only_smiles': sa_info['smiles'],
                'sa_only_sa_mic': sa_info['sa_mic'],
                'sa_only_ec_mic': sa_info['ec_mic'],
                'sa_only_logp': sa_info['alogp'],
                'sa_only_tpsa': sa_info['psa'],
                'sa_only_hbd': sa_info['hbd'],
                'sa_only_hba': sa_info['hba'],
                'dual_id': ec_cid,
                'dual_smiles': ec_info['smiles'],
                'dual_sa_mic': ec_info['sa_mic'],
                'dual_ec_mic': ec_info['ec_mic'],
                'dual_logp': ec_info['alogp'],
                'dual_tpsa': ec_info['psa'],
                'dual_hbd': ec_info['hbd'],
                'dual_hba': ec_info['hba'],
                'conversion_type': 'SA-only → EC-only',
                'delta_logp': ec_info['alogp'] - sa_info['alogp'],
                'delta_tpsa': ec_info['psa'] - sa_info['psa'],
                'delta_hbd': ec_info['hbd'] - sa_info['hbd'],
            })

print(f"\n{'='*70}")
print(f"RESULTS")
print(f"{'='*70}")
print(f"Total conversion pairs: {len(pairs)}")

if pairs:
    pairs_df = pd.DataFrame(pairs)
    print(f"\nBy conversion type:")
    print(pairs_df['conversion_type'].value_counts().to_string())
    print(f"\nUnique SA-only compounds: {pairs_df['sa_only_id'].nunique()}")
    print(f"Unique target compounds: {pairs_df['dual_id'].nunique()}")
    print(f"Unique scaffolds: {pairs_df['scaffold_smiles'].nunique()}")

    # Property change statistics
    print(f"\nProperty changes (SA-only → target):")
    for prop in ['delta_logp', 'delta_tpsa', 'delta_hbd']:
        vals = pairs_df[prop].dropna()
        print(f"  {prop}: mean={vals.mean():.2f}, median={vals.median():.2f}, "
              f"range=[{vals.min():.2f}, {vals.max():.2f}]")

    # Deduplicate: keep best pair per scaffold (most potent EC MIC)
    pairs_df_sorted = pairs_df.sort_values('dual_ec_mic', ascending=True)
    best_per_scaffold = pairs_df_sorted.drop_duplicates(subset='scaffold_smiles', keep='first')
    print(f"\nBest pair per scaffold: {len(best_per_scaffold)}")

    # Show top 20 by EC potency
    print(f"\nTop 20 conversion pairs (by target EC potency):")
    top20 = best_per_scaffold.nsmallest(20, 'dual_ec_mic')
    for _, row in top20.iterrows():
        scaf = row['scaffold_smiles'][:40]
        print(f"  {scaf:40s} | {row['sa_only_id']:15s} (SA MIC={row['sa_only_sa_mic']:.2f}, EC MIC={row['sa_only_ec_mic']:.1f})")
        print(f"  {'':40s} → {row['dual_id']:15s} (SA MIC={row['dual_sa_mic']:.2f}, EC MIC={row['dual_ec_mic']:.3f})")
        print(f"  {'':40s}   ΔLogP={row['delta_logp']:+.2f}, ΔTPSA={row['delta_tpsa']:+.1f}, ΔHBD={row['delta_hbd']:+.0f}")
        print()

    # Save
    pairs_df.to_csv(RESULTS_DIR / 'conversion_pairs_experimental.csv', index=False)
    best_per_scaffold.to_csv(RESULTS_DIR / 'conversion_pairs_best_per_scaffold.csv', index=False)

    # Also save SA-only compounds without any conversion partner (need prediction)
    sa_only_no_partner = sa_only_cids - set(pairs_df['sa_only_id'])
    print(f"\nSA-only compounds with NO conversion partner: {len(sa_only_no_partner)}")
    print(f"  → These would need RGCN prediction to assess EC activity potential")

    no_partner_df = combined.loc[list(sa_only_no_partner)].copy()
    no_partner_df.index.name = 'COMPOUND_ID'
    no_partner_df.to_csv(RESULTS_DIR / 'sa_only_no_ec_partner.csv')

    # Summary
    summary_lines = [
        "GRAM-POSITIVE → GRAM-NEGATIVE CONVERSION PAIR MINING",
        "=" * 60,
        f"\nIntersectional compounds (tested against both SA and EC): {len(shared_ids)}",
        f"  SA-only active: {len(sa_only_cids)}",
        f"  EC-only active: {len(ec_only_cids)}",
        f"  Dual (SA+EC) active: {len(dual_cids)}",
        f"\nConversion pairs found: {len(pairs)}",
        f"  SA-only → Dual: {(pairs_df['conversion_type']=='SA-only → Dual (SA+EC)').sum()}",
        f"  SA-only → EC-only: {(pairs_df['conversion_type']=='SA-only → EC-only').sum()}",
        f"  Unique scaffolds: {pairs_df['scaffold_smiles'].nunique()}",
        f"  Unique SA-only compounds: {pairs_df['sa_only_id'].nunique()}",
        f"  Unique target compounds: {pairs_df['dual_id'].nunique()}",
        f"\nSA-only compounds needing RGCN prediction: {len(sa_only_no_partner)}",
        f"\nProperty trends in successful conversions:",
        f"  ΔLogP: {pairs_df['delta_logp'].mean():+.2f} (mean)",
        f"  ΔTPSA: {pairs_df['delta_tpsa'].mean():+.1f} (mean)",
        f"  ΔHBD: {pairs_df['delta_hbd'].mean():+.1f} (mean)",
    ]
    with open(RESULTS_DIR / 'conversion_mining_summary.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary_lines))

    print(f"\nAll results saved to {RESULTS_DIR}")
else:
    print("\nNo conversion pairs found!")
