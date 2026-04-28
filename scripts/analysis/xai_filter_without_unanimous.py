"""
XAI Filter Without Unanimous Agreement — Johannes's Proposed Analysis
=====================================================================
Tests what happens when the XAI attribution filter is applied directly
after the AI prediction filter, WITHOUT requiring unanimous agreement.

Compares:
1. AI Filter only (ensemble avg > threshold)
2. AI Filter + XAI attribution (skip unanimous)
3. AI Filter + Unanimous only (current step 2)
4. AI Filter + Unanimous + XAI (current full pipeline)

This answers: "Does XAI independently improve enrichment, or is it
entirely subsumed by unanimous agreement?"
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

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


def compute_metrics(subset, total_actives, baseline_rate, total_lib):
    """Compute enrichment metrics for a subset."""
    n = len(subset)
    if n == 0:
        return {'N': 0, 'TP': 0, 'FP': 0, 'Precision_pct': 0, 'Enrichment': 0,
                'Recall_pct': 0, 'Library_pct': 0}
    tp = (subset['activity_classification'] == 'active').sum()
    fp = n - tp
    precision = tp / n
    enrichment = precision / baseline_rate if baseline_rate > 0 else 0
    recall = tp / total_actives if total_actives > 0 else 0
    return {
        'N': n, 'TP': int(tp), 'FP': int(fp),
        'Precision_pct': round(precision * 100, 4),
        'Enrichment': round(enrichment, 1),
        'Recall_pct': round(recall * 100, 2),
        'Library_pct': round(n / total_lib * 100, 2),
    }


def analyze_pathogen(pk, info):
    """Full analysis for one pathogen."""
    print(f"\n{'='*70}")
    print(f"  {info['name']} ({pk})")
    print(f"{'='*70}")

    df = pd.read_csv(ECBD_DIR / info['file'], usecols=COLS_NEEDED, low_memory=False)
    is_active = df['activity_classification'] == 'active'
    total = len(df)
    total_actives = int(is_active.sum())
    baseline_rate = total_actives / total

    print(f"  Total: {total:,}  Actives: {total_actives}  Baseline: {baseline_rate:.4%}")

    # 1. AI Filter (all predicted actives)
    ai_pred = df[df['prediction'] == 1]

    # 2. AI + XAI attribution (NO unanimous requirement)
    # Check data availability for non-unanimous compounds
    non_unan_pred = ai_pred[ai_pred['ensemble_agreement'] != 'HIGH']
    n_non_unan = len(non_unan_pred)
    n_has_consistency = non_unan_pred['reliability_consistency_pct'].notna().sum()
    n_has_attribution = non_unan_pred['reliability_avg_attribution'].notna().sum()
    print(f"\n  Non-unanimous predicted actives: {n_non_unan}")
    print(f"    Has consistency data: {n_has_consistency} ({n_has_consistency/max(n_non_unan,1)*100:.1f}%)")
    print(f"    Has attribution data: {n_has_attribution} ({n_has_attribution/max(n_non_unan,1)*100:.1f}%)")

    # XAI criteria (OR logic = current implementation)
    xai_mask = (
        (ai_pred['reliability_consistency_pct'] >= 70) |
        (ai_pred['reliability_avg_attribution'] > 0.1)
    )
    ai_xai = ai_pred[xai_mask]

    # XAI with mean attribution > 0.1 only (simpler criterion)
    xai_mean_mask = ai_pred['reliability_avg_attribution'] > 0.1
    ai_xai_mean = ai_pred[xai_mean_mask]

    # XAI with consistency >= 70% only
    xai_cons_mask = ai_pred['reliability_consistency_pct'] >= 70
    ai_xai_cons = ai_pred[xai_cons_mask]

    # 3. Unanimous only
    unanimous = ai_pred[ai_pred['ensemble_agreement'] == 'HIGH']

    # 4. Unanimous + XAI (full pipeline)
    unan_xai_mask = (
        (unanimous['reliability_consistency_pct'] >= 70) |
        (unanimous['reliability_avg_attribution'] > 0.1)
    )
    unan_xai = unanimous[unan_xai_mask]

    # Compute all metrics
    scenarios = [
        ('1. AI Filter (baseline)', ai_pred),
        ('2a. AI + XAI (consistency>=70 OR attr>0.1)', ai_xai),
        ('2b. AI + XAI (attr>0.1 only)', ai_xai_mean),
        ('2c. AI + XAI (consistency>=70 only)', ai_xai_cons),
        ('3. AI + Unanimous only', unanimous),
        ('4. AI + Unanimous + XAI (current)', unan_xai),
    ]

    results = []
    fmt = "  {:<50s} N={:>6,}  TP={:>4}  Prec={:>7.3f}%  Enrich={:>5.1f}x  Recall={:>5.1f}%"
    for label, subset in scenarios:
        m = compute_metrics(subset, total_actives, baseline_rate, total)
        m['Pathogen'] = pk
        m['Scenario'] = label
        results.append(m)
        print(fmt.format(label, m['N'], m['TP'], m['Precision_pct'], m['Enrichment'], m['Recall_pct']))

    return results


def main():
    print("XAI FILTER WITHOUT UNANIMOUS AGREEMENT")
    print("=" * 70)
    print("Johannes's question: Does XAI independently improve enrichment")
    print("when applied directly after the AI filter?")

    all_results = []
    for pk, info in PATHOGENS.items():
        all_results.extend(analyze_pathogen(pk, info))

    # Save results
    df_out = pd.DataFrame(all_results)
    cols = ['Pathogen', 'Scenario', 'N', 'TP', 'FP', 'Precision_pct', 'Enrichment', 'Recall_pct', 'Library_pct']
    df_out = df_out[cols]
    output_file = OUTPUT_DIR / "xai_filter_without_unanimous.csv"
    df_out.to_csv(output_file, index=False)
    print(f"\n\nResults saved to: {output_file}")

    # Summary comparison table
    print("\n" + "=" * 70)
    print("SUMMARY: Does XAI independently improve enrichment?")
    print("=" * 70)
    for pk in ['SA', 'EC', 'CA']:
        sub = df_out[df_out['Pathogen'] == pk]
        print(f"\n  {pk}:")
        for _, row in sub.iterrows():
            print(f"    {row['Scenario']:<50s} {row['Enrichment']:>5.1f}x  (N={row['N']:,}, TP={row['TP']})")

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print("If Scenario 2 enrichment >> Scenario 1 enrichment:")
    print("  => XAI has independent filtering value")
    print("If Scenario 2 enrichment ~ Scenario 1 enrichment:")
    print("  => XAI filtering value is subsumed by unanimous agreement")
    print("Compare Scenario 2 vs Scenario 3 to see relative contributions")


if __name__ == "__main__":
    main()
