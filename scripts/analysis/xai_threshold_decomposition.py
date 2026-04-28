"""
Task 1A: XAI Threshold Decomposition Analysis
==============================================
Decomposes the XAI-enhanced filter into its component criteria to show
what each threshold contributes independently.

For each pathogen, computes:
1. >70% fragment consistency alone
2. Mean attribution >0.1 alone
3. Both conditions (AND logic) - more stringent
4. Either condition (OR logic) - current implementation (= HIGH reliability)

All analyses are on ECBD predicted actives with HIGH ensemble agreement (unanimous).
"""

import pandas as pd
import numpy as np
from pathlib import Path

ECBD_DIR = Path(r"C:\Users\uqaonawo\OneDrive - The University of Queensland\Documents\Codes_Repo\ECDB_EU\New\clean_validation_sets")
OUTPUT_DIR = Path(r"C:\Users\uqaonawo\OneDrive - The University of Queensland\Desktop\fragments_analysis\results\statistics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATHOGENS = {
    'SA': {'file': 'S_aureus_ECBD_predictions.csv', 'name': 'S. aureus'},
    'EC': {'file': 'E_coli_ECBD_predictions.csv', 'name': 'E. coli'},
    'CA': {'file': 'C_albicans_ECBD_predictions.csv', 'name': 'C. albicans'},
}

COLS_NEEDED = [
    'COMPOUND_ID', 'prediction', 'activity_classification',
    'ensemble_agreement', 'reliability_status', 'decision_scenario',
    'reliability_consistency_pct', 'reliability_avg_attribution'
]


def analyze_pathogen(pathogen_key, info):
    """Analyze threshold decomposition for one pathogen."""
    print(f"\n{'='*60}")
    print(f"  {info['name']} ({pathogen_key})")
    print(f"{'='*60}")

    df = pd.read_csv(ECBD_DIR / info['file'], usecols=COLS_NEEDED)
    is_active = df['activity_classification'] == 'active'

    total = len(df)
    total_actives = is_active.sum()
    baseline_rate = total_actives / total

    print(f"  Total compounds: {total:,}")
    print(f"  Total actives: {total_actives} ({baseline_rate:.4%})")

    # Step 1: AI-predicted actives (standard ensemble prediction)
    ai_pred = df[df['prediction'] == 1]
    ai_tp = (ai_pred['activity_classification'] == 'active').sum()
    ai_precision = ai_tp / len(ai_pred) if len(ai_pred) > 0 else 0
    ai_enrichment = ai_precision / baseline_rate if baseline_rate > 0 else 0

    print(f"\n  AI Filter (all predicted actives):")
    print(f"    N={len(ai_pred):,}, TP={ai_tp}, Precision={ai_precision:.4%}, Enrichment={ai_enrichment:.1f}x")

    # Step 2: Among AI-predicted actives with HIGH agreement (unanimous ensemble)
    unanimous = ai_pred[ai_pred['ensemble_agreement'] == 'HIGH']
    unan_tp = (unanimous['activity_classification'] == 'active').sum()
    unan_precision = unan_tp / len(unanimous) if len(unanimous) > 0 else 0
    unan_enrichment = unan_precision / baseline_rate if baseline_rate > 0 else 0

    print(f"\n  Unanimous Agreement Only (HIGH agreement, no attribution filter):")
    print(f"    N={len(unanimous):,}, TP={unan_tp}, Precision={unan_precision:.4%}, Enrichment={unan_enrichment:.1f}x")

    # Step 3: Among unanimous, apply different attribution criteria
    # Criterion 1: >=70% consistency alone
    crit_70 = unanimous[unanimous['reliability_consistency_pct'] >= 70]
    crit_70_tp = (crit_70['activity_classification'] == 'active').sum()

    # Criterion 2: Mean attribution > 0.1 alone
    crit_mean = unanimous[unanimous['reliability_avg_attribution'] > 0.1]
    crit_mean_tp = (crit_mean['activity_classification'] == 'active').sum()

    # AND logic: both criteria
    crit_and = unanimous[
        (unanimous['reliability_consistency_pct'] >= 70) &
        (unanimous['reliability_avg_attribution'] > 0.1)
    ]
    crit_and_tp = (crit_and['activity_classification'] == 'active').sum()

    # OR logic: either criterion (= current Scenario A implementation)
    crit_or = unanimous[
        (unanimous['reliability_consistency_pct'] >= 70) |
        (unanimous['reliability_avg_attribution'] > 0.1)
    ]
    crit_or_tp = (crit_or['activity_classification'] == 'active').sum()

    # Verify OR logic matches Scenario A
    scenario_a = ai_pred[ai_pred['decision_scenario'] == 'A']
    scenario_a_tp = (scenario_a['activity_classification'] == 'active').sum()

    results = {}
    for label, subset, tp in [
        ('AI Filter (baseline)', ai_pred, ai_tp),
        ('Unanimous Agreement only', unanimous, unan_tp),
        ('>=70% consistency alone', crit_70, crit_70_tp),
        ('Mean attribution >0.1 alone', crit_mean, crit_mean_tp),
        ('AND (both criteria)', crit_and, crit_and_tp),
        ('OR (either criterion) = Scenario A', crit_or, crit_or_tp),
    ]:
        n = len(subset)
        precision = tp / n if n > 0 else 0
        enrichment = precision / baseline_rate if baseline_rate > 0 else 0
        recall = tp / total_actives if total_actives > 0 else 0
        coverage = tp / ai_tp if ai_tp > 0 else 0

        results[label] = {
            'N_compounds': n,
            'TP': tp,
            'FP': n - tp,
            'Precision': precision,
            'Recall': recall,
            'Enrichment': enrichment,
            'Coverage_of_AI_TPs': coverage,
            'Pct_of_library': n / total,
        }

        print(f"\n  {label}:")
        print(f"    N={n:,}, TP={tp}, FP={n-tp:,}")
        print(f"    Precision={precision:.4%}, Enrichment={enrichment:.1f}x")
        print(f"    Recall={recall:.2%}, Coverage={coverage:.2%}")

    # Verify match
    print(f"\n  Verification: OR logic N={len(crit_or)}, Scenario A N={len(scenario_a)}")
    if len(crit_or) != len(scenario_a):
        print(f"  WARNING: OR logic does not exactly match Scenario A!")

    # Overlap analysis: which compounds meet which criteria
    unan_idx = set(unanimous.index)
    meets_70 = set(unanimous[unanimous['reliability_consistency_pct'] >= 70].index)
    meets_mean = set(unanimous[unanimous['reliability_avg_attribution'] > 0.1].index)
    only_70 = meets_70 - meets_mean
    only_mean = meets_mean - meets_70
    both = meets_70 & meets_mean
    neither = unan_idx - meets_70 - meets_mean

    print(f"\n  Overlap Analysis (among {len(unanimous):,} unanimous predictions):")
    print(f"    Meet ONLY 70% consistency: {len(only_70):,}")
    print(f"    Meet ONLY mean >0.1:       {len(only_mean):,}")
    print(f"    Meet BOTH:                 {len(both):,}")
    print(f"    Meet NEITHER:              {len(neither):,}")

    return {pathogen_key: results}


def main():
    print("XAI THRESHOLD DECOMPOSITION ANALYSIS")
    print("=" * 60)

    all_results = []

    for pk, info in PATHOGENS.items():
        pathogen_results = analyze_pathogen(pk, info)

        for criteria_label, metrics in pathogen_results[pk].items():
            row = {'Pathogen': pk, 'Criterion': criteria_label}
            row.update(metrics)
            all_results.append(row)

    df = pd.DataFrame(all_results)

    # Format for output
    df['Precision_pct'] = (df['Precision'] * 100).round(4)
    df['Recall_pct'] = (df['Recall'] * 100).round(2)
    df['Coverage_pct'] = (df['Coverage_of_AI_TPs'] * 100).round(2)
    df['Library_pct'] = (df['Pct_of_library'] * 100).round(2)
    df['Enrichment'] = df['Enrichment'].round(1)

    output_file = OUTPUT_DIR / "xai_threshold_decomposition.csv"
    df.to_csv(output_file, index=False)
    print(f"\n\nResults saved to: {output_file}")

    # Print summary table
    print("\n" + "=" * 80)
    print("SUMMARY TABLE FOR MANUSCRIPT")
    print("=" * 80)
    print(f"{'Pathogen':<4} {'Criterion':<35} {'N':>6} {'TP':>4} {'Precision':>10} {'Enrichment':>10} {'Recall':>8}")
    print("-" * 80)
    for _, row in df.iterrows():
        print(f"{row['Pathogen']:<4} {row['Criterion']:<35} {row['N_compounds']:>6,} {row['TP']:>4} "
              f"{row['Precision_pct']:>9.2f}% {row['Enrichment']:>9.1f}x {row['Recall_pct']:>7.1f}%")

    return df


if __name__ == "__main__":
    main()
