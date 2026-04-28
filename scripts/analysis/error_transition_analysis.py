"""
Task 1B: Error Transition / FP Removal Analysis
================================================
Compares AI Filter vs XAI-Enhanced Filter (Scenario A) to show:
- How many FPs are removed by XAI filtering
- How many TPs are retained
- The filtering funnel per pathogen

This demonstrates that XAI filtering preferentially removes FPs over TPs.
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
]


def analyze_pathogen(pathogen_key, info):
    """Analyze error transitions for one pathogen."""
    print(f"\n{'='*70}")
    print(f"  {info['name']} ({pathogen_key})")
    print(f"{'='*70}")

    df = pd.read_csv(ECBD_DIR / info['file'], usecols=COLS_NEEDED)
    is_active = df['activity_classification'] == 'active'

    total = len(df)
    total_actives = is_active.sum()
    total_inactives = total - total_actives
    baseline_rate = total_actives / total

    # === Full dataset classification ===
    pred_active = df['prediction'] == 1
    pred_inactive = df['prediction'] == 0

    # Standard AI filter confusion matrix
    ai_tp = (pred_active & is_active).sum()
    ai_fp = (pred_active & ~is_active).sum()
    ai_fn = (pred_inactive & is_active).sum()
    ai_tn = (pred_inactive & ~is_active).sum()

    print(f"\n  FULL DATASET: {total:,} compounds ({total_actives} actives, {total_inactives:,} inactives)")
    print(f"\n  AI Filter Confusion Matrix:")
    print(f"    TP={ai_tp:,}  FP={ai_fp:,}")
    print(f"    FN={ai_fn:,}  TN={ai_tn:,}")
    print(f"    Precision: {ai_tp/(ai_tp+ai_fp):.4%}")
    print(f"    Recall: {ai_tp/(ai_tp+ai_fn):.4%}")

    # === XAI-Enhanced Filter (Scenario A) ===
    # Scenario A is a SUBSET of predicted actives
    scenario_a = df[df['decision_scenario'] == 'A']
    xai_active = scenario_a[scenario_a['prediction'] == 1]
    xai_tp = (xai_active['activity_classification'] == 'active').sum()
    xai_fp = (xai_active['activity_classification'] != 'active').sum()

    print(f"\n  XAI-Enhanced (Scenario A) among predicted actives:")
    print(f"    TP={xai_tp:,}  FP={xai_fp:,}")
    if len(xai_active) > 0:
        print(f"    Precision: {xai_tp/len(xai_active):.4%}")

    # === Transition Analysis ===
    # Among AI-predicted actives, what happens with XAI filtering?
    ai_pred_actives = df[pred_active].copy()
    ai_pred_actives['passes_xai'] = ai_pred_actives['decision_scenario'] == 'A'
    ai_pred_actives['is_active'] = ai_pred_actives['activity_classification'] == 'active'

    # Transitions
    tp_retained = ((ai_pred_actives['is_active']) & (ai_pred_actives['passes_xai'])).sum()
    tp_removed = ((ai_pred_actives['is_active']) & (~ai_pred_actives['passes_xai'])).sum()
    fp_retained = ((~ai_pred_actives['is_active']) & (ai_pred_actives['passes_xai'])).sum()
    fp_removed = ((~ai_pred_actives['is_active']) & (~ai_pred_actives['passes_xai'])).sum()

    tp_retention_rate = tp_retained / ai_tp if ai_tp > 0 else 0
    fp_removal_rate = fp_removed / ai_fp if ai_fp > 0 else 0
    selectivity_ratio = fp_removal_rate / (1 - tp_retention_rate) if (1 - tp_retention_rate) > 0 else float('inf')

    print(f"\n  TRANSITION ANALYSIS (AI -> XAI filtering):")
    print(f"  {'Category':<30} {'Count':>6} {'Rate':>10}")
    print(f"  {'-'*50}")
    print(f"  {'AI-TP -> XAI-retained (kept)':<30} {tp_retained:>6} {tp_retention_rate:>9.1%}")
    print(f"  {'AI-TP -> XAI-removed (lost)':<30} {tp_removed:>6} {1-tp_retention_rate:>9.1%}")
    print(f"  {'AI-FP -> XAI-removed (filtered)':<30} {fp_removed:>6} {fp_removal_rate:>9.1%}")
    print(f"  {'AI-FP -> XAI-retained (noise)':<30} {fp_retained:>6} {1-fp_removal_rate:>9.1%}")
    print(f"\n  TP Retention Rate: {tp_retention_rate:.1%}")
    print(f"  FP Removal Rate:  {fp_removal_rate:.1%}")
    print(f"  Selectivity Ratio (FP removal / TP loss): {selectivity_ratio:.2f}x")
    print(f"    -> XAI removes FPs {selectivity_ratio:.1f}x more aggressively than TPs")

    # === Precision improvement ===
    ai_precision = ai_tp / (ai_tp + ai_fp) if (ai_tp + ai_fp) > 0 else 0
    xai_precision = xai_tp / (xai_tp + xai_fp) if (xai_tp + xai_fp) > 0 else 0
    precision_fold = xai_precision / ai_precision if ai_precision > 0 else 0

    print(f"\n  PRECISION IMPROVEMENT:")
    print(f"    AI Filter:  {ai_precision:.4%} ({ai_tp} TP / {ai_tp+ai_fp:,} predicted)")
    print(f"    XAI Filter: {xai_precision:.4%} ({xai_tp} TP / {xai_tp+xai_fp:,} predicted)")
    print(f"    Improvement: {precision_fold:.2f}x")

    # === Also analyze what happens to AI-predicted INACTIVES ===
    ai_pred_inactives = df[pred_inactive].copy()
    fn_in_inactive = (ai_pred_inactives['activity_classification'] == 'active').sum()
    tn_in_inactive = (ai_pred_inactives['activity_classification'] != 'active').sum()

    # XAI can't rescue FNs since they're already classified as inactive
    print(f"\n  AI-PREDICTED INACTIVES (XAI cannot rescue these):")
    print(f"    True Negatives: {tn_in_inactive:,}")
    print(f"    False Negatives: {fn_in_inactive} (missed actives)")
    print(f"    FN rate: {fn_in_inactive/total_actives:.1%} of all actives")

    # === Scenario breakdown for FP removal ===
    fp_compounds = ai_pred_actives[~ai_pred_actives['is_active']]
    print(f"\n  WHERE DO REMOVED FPs GO? (Scenario distribution of AI FPs):")
    scenario_dist = fp_compounds['decision_scenario'].value_counts()
    for sc in ['A', 'B', 'C', 'D']:
        count = scenario_dist.get(sc, 0)
        pct = count / len(fp_compounds) * 100 if len(fp_compounds) > 0 else 0
        label = "retained" if sc == 'A' else "removed"
        print(f"    Scenario {sc}: {count:,} ({pct:.1f}%) - {label}")

    return {
        'Pathogen': pathogen_key,
        'Total_Compounds': total,
        'Total_Actives': total_actives,
        'Baseline_Rate': baseline_rate,
        'AI_Predicted_Actives': ai_tp + ai_fp,
        'AI_TP': ai_tp,
        'AI_FP': ai_fp,
        'AI_FN': ai_fn,
        'AI_Precision': ai_precision,
        'XAI_Predicted_Actives': xai_tp + xai_fp,
        'XAI_TP': xai_tp,
        'XAI_FP': xai_fp,
        'XAI_Precision': xai_precision,
        'TP_Retained': tp_retained,
        'TP_Removed': tp_removed,
        'FP_Retained': fp_retained,
        'FP_Removed': fp_removed,
        'TP_Retention_Rate': tp_retention_rate,
        'FP_Removal_Rate': fp_removal_rate,
        'Selectivity_Ratio': selectivity_ratio,
        'Precision_Fold_Improvement': precision_fold,
    }


def main():
    print("ERROR TRANSITION ANALYSIS: AI Filter -> XAI-Enhanced Filter")
    print("=" * 70)

    all_results = []
    for pk, info in PATHOGENS.items():
        result = analyze_pathogen(pk, info)
        all_results.append(result)

    df = pd.DataFrame(all_results)

    output_file = OUTPUT_DIR / "error_transition_analysis.csv"
    df.to_csv(output_file, index=False)
    print(f"\n\nResults saved to: {output_file}")

    # Print compact summary table
    print("\n" + "=" * 80)
    print("COMPACT SUMMARY FOR MANUSCRIPT")
    print("=" * 80)
    print(f"{'':4} {'AI Filter':>30} {'XAI Filter':>30} {'XAI Effect':>20}")
    print(f"{'':4} {'Pred  TP   FP   Prec':>30} {'Pred  TP   FP   Prec':>30} {'TP Ret  FP Rem  Sel':>20}")
    print("-" * 85)
    for _, row in df.iterrows():
        print(f"{row['Pathogen']:3s}  "
              f"{row['AI_Predicted_Actives']:>5,} {row['AI_TP']:>4} {row['AI_FP']:>5,} {row['AI_Precision']:>6.2%}   "
              f"{row['XAI_Predicted_Actives']:>5,} {row['XAI_TP']:>4} {row['XAI_FP']:>5,} {row['XAI_Precision']:>6.2%}   "
              f"{row['TP_Retention_Rate']:>5.1%} {row['FP_Removal_Rate']:>6.1%} {row['Selectivity_Ratio']:>5.1f}x")

    return df


if __name__ == "__main__":
    main()
