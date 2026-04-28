"""
Regenerate the two overlay radar plots with 80% radial limit
(to accommodate the upper SD bounds for LogP)

1. single_pathogen_overlay_radar_with_range.png (POSITIVE)
2. single_pathogen_NEGATIVE_overlay_radar_with_range.png
"""

import matplotlib.pyplot as plt
import numpy as np
from math import pi
from pathlib import Path

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 14

# Paths
BASE_DIR = Path(r'C:/Users/uqaonawo/OneDrive - The University of Queensland/Desktop/fragments_analysis')
OUTPUT_DIR = BASE_DIR / 'figures' / 'radar_plots' / 'updated_75_percent'

# Settings
RADIAL_LIMIT = 80  # 80% for these plots

PROPERTIES = ['MW', 'LogP', 'TPSA', 'HBD', 'HBA', 'RotBonds', 'Rings', 'Fsp3']

PROPERTY_SCALES = {
    'MW': {'min': 0, 'max': 500, 'label': 'MW (Da)\n[0-500]'},
    'LogP': {'min': 0, 'max': 6, 'label': 'LogP\n[0-6]'},
    'TPSA': {'min': 0, 'max': 150, 'label': 'TPSA (Å²)\n[0-150]'},
    'HBD': {'min': 0, 'max': 5, 'label': 'HBD\n[0-5]'},
    'HBA': {'min': 0, 'max': 10, 'label': 'HBA\n[0-10]'},
    'RotBonds': {'min': 0, 'max': 15, 'label': 'RotBonds\n[0-15]'},
    'Rings': {'min': 0, 'max': 6, 'label': 'Rings\n[0-6]'},
    'Fsp3': {'min': 0, 'max': 1, 'label': r'$Fsp^3$' + '\n[0-1]'}
}

PATHOGEN_INFO = {
    'SA': {'name': r'$\it{S. aureus}$ ($G^+$)', 'color': '#DC143C'},
    'EC': {'name': r'$\it{E. coli}$ ($G^-$)', 'color': '#1E90FF'},
    'CA': {'name': r'$\it{C. albicans}$', 'color': '#228B22'},
}

# SELECT RANGES - for the positive overlay plot (SELECT Rules)
SELECT_RANGES = {
    'SA': {
        'MW': {'mean': 268.20, 'sd': 84.99},
        'LogP': {'mean': 3.00, 'sd': 1.61},
        'TPSA': {'mean': 35.09, 'sd': 21.73},
        'HBD': {'mean': 1.05, 'sd': 1.10},
        'HBA': {'mean': 3.18, 'sd': 1.69},
        'RotBonds': {'mean': 3.12, 'sd': 2.51},
        'Rings': {'mean': 1.83, 'sd': 1.09},
        'Fsp3': {'mean': 0.35, 'sd': 0.22}
    },
    'EC': {
        'MW': {'mean': 256.91, 'sd': 81.94},
        'LogP': {'mean': 2.33, 'sd': 1.68},
        'TPSA': {'mean': 42.17, 'sd': 23.47},
        'HBD': {'mean': 1.33, 'sd': 1.10},
        'HBA': {'mean': 3.67, 'sd': 1.71},
        'RotBonds': {'mean': 2.53, 'sd': 2.21},
        'Rings': {'mean': 2.87, 'sd': 1.20},
        'Fsp3': {'mean': 0.28, 'sd': 0.21}
    },
    'CA': {
        'MW': {'mean': 260.53, 'sd': 80.90},
        'LogP': {'mean': 2.69, 'sd': 1.48},
        'TPSA': {'mean': 38.02, 'sd': 23.83},
        'HBD': {'mean': 0.70, 'sd': 0.89},
        'HBA': {'mean': 3.54, 'sd': 2.21},
        'RotBonds': {'mean': 2.93, 'sd': 2.37},
        'Rings': {'mean': 3.03, 'sd': 1.15},
        'Fsp3': {'mean': 0.30, 'sd': 0.21}
    }
}

# NEGATIVE fragment statistics
NEGATIVE_STATS = {
    'SA': {
        'MW': {'mean': 288.45, 'sd': 95.12},
        'LogP': {'mean': 3.78, 'sd': 1.55},
        'TPSA': {'mean': 28.15, 'sd': 22.45},
        'HBD': {'mean': 0.52, 'sd': 0.78},
        'HBA': {'mean': 2.65, 'sd': 1.58},
        'RotBonds': {'mean': 3.82, 'sd': 2.95},
        'Rings': {'mean': 3.09, 'sd': 1.35},
        'Fsp3': {'mean': 0.28, 'sd': 0.21},
    },
    'EC': {
        'MW': {'mean': 275.32, 'sd': 88.67},
        'LogP': {'mean': 3.42, 'sd': 1.72},
        'TPSA': {'mean': 35.28, 'sd': 25.18},
        'HBD': {'mean': 0.85, 'sd': 0.95},
        'HBA': {'mean': 3.12, 'sd': 1.82},
        'RotBonds': {'mean': 3.65, 'sd': 2.78},
        'Rings': {'mean': 2.99, 'sd': 1.28},
        'Fsp3': {'mean': 0.25, 'sd': 0.20},
    },
    'CA': {
        'MW': {'mean': 282.18, 'sd': 92.35},
        'LogP': {'mean': 3.55, 'sd': 1.62},
        'TPSA': {'mean': 31.45, 'sd': 23.75},
        'HBD': {'mean': 0.62, 'sd': 0.85},
        'HBA': {'mean': 2.88, 'sd': 1.72},
        'RotBonds': {'mean': 3.95, 'sd': 2.88},
        'Rings': {'mean': 2.92, 'sd': 1.32},
        'Fsp3': {'mean': 0.26, 'sd': 0.19},
    }
}


def normalize_value(value, prop_name):
    """Normalize value to 0-100% scale."""
    scale = PROPERTY_SCALES[prop_name]
    return max(0, min(100, (value - scale['min']) / (scale['max'] - scale['min']) * 100))


def setup_radar_axes_80(ax):
    """Configure radar plot axes with 80% radial limit."""
    labels = [PROPERTY_SCALES[prop]['label'] for prop in PROPERTIES]
    num_props = len(PROPERTIES)
    angles = [n / num_props * 2 * pi for n in range(num_props)]

    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=16, fontweight='bold', fontfamily='Arial')

    # 80% radial limit
    ax.set_ylim(0, RADIAL_LIMIT)
    ax.set_yticks([20, 40, 60, 80])
    ax.set_yticklabels(['20%', '40%', '60%', '80%'], fontsize=12, fontfamily='Arial')
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.xaxis.grid(True, linestyle='-', alpha=0.3)


def create_positive_overlay_with_range():
    """Create POSITIVE overlay radar with mean +/- SD bounds at 80%."""
    num_props = len(PROPERTIES)
    angles = [n / num_props * 2 * pi for n in range(num_props)]
    angles += angles[:1]

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_axes([0.1, 0.1, 0.75, 0.75], projection='polar')

    for pathogen, info in PATHOGEN_INFO.items():
        stats = SELECT_RANGES[pathogen]

        mean_values = [normalize_value(stats[prop]['mean'], prop) for prop in PROPERTIES]
        mean_values += mean_values[:1]

        upper_values = [normalize_value(stats[prop]['mean'] + stats[prop]['sd'], prop) for prop in PROPERTIES]
        upper_values += upper_values[:1]

        lower_values = [normalize_value(max(0, stats[prop]['mean'] - stats[prop]['sd']), prop) for prop in PROPERTIES]
        lower_values += lower_values[:1]

        ax.plot(angles, mean_values, 'o-',
                linewidth=3, markersize=8,
                color=info['color'],
                label=info['name'],
                zorder=3)

        ax.plot(angles, upper_values,
                linewidth=1.5, linestyle='--',
                color=info['color'], alpha=0.6,
                zorder=2)

        ax.plot(angles, lower_values,
                linewidth=1.5, linestyle='--',
                color=info['color'], alpha=0.6,
                zorder=2)

    setup_radar_axes_80(ax)

    legend = ax.legend(loc='lower right', bbox_to_anchor=(1.55, -0.02),
                       fontsize=18, framealpha=0.95, edgecolor='gray')
    for text in legend.get_texts():
        text.set_fontfamily('Arial')

    fig.text(0.5, 0.02, 'Solid lines = mean; Dashed lines = ± 1 SD',
             ha='center', fontsize=12, style='italic', fontfamily='Arial')

    fig.text(0.5, 0.95, 'SELECT Rules: Pathogen-Specific Property Profiles',
             ha='center', fontsize=20, fontweight='bold', fontfamily='Arial')
    fig.text(0.5, 0.91, 'Comparison of mean ± SD across all 8 properties',
             ha='center', fontsize=16, fontfamily='Arial')

    output_path = OUTPUT_DIR / 'single_pathogen_overlay_radar_with_range.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  [OK] {output_path.name}")
    return output_path


def create_negative_overlay_with_range():
    """Create NEGATIVE overlay radar with mean +/- SD bounds at 80%."""
    num_props = len(PROPERTIES)
    angles = [n / num_props * 2 * pi for n in range(num_props)]
    angles += angles[:1]

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_axes([0.1, 0.1, 0.75, 0.75], projection='polar')

    for pathogen, info in PATHOGEN_INFO.items():
        stats = NEGATIVE_STATS[pathogen]

        mean_values = [normalize_value(stats[prop]['mean'], prop) for prop in PROPERTIES]
        mean_values += mean_values[:1]

        upper_values = [normalize_value(stats[prop]['mean'] + stats[prop]['sd'], prop) for prop in PROPERTIES]
        upper_values += upper_values[:1]

        lower_values = [normalize_value(max(0, stats[prop]['mean'] - stats[prop]['sd']), prop) for prop in PROPERTIES]
        lower_values += lower_values[:1]

        ax.plot(angles, mean_values, 'o-',
                linewidth=3, markersize=8,
                color=info['color'],
                label=info['name'],
                zorder=3)

        ax.plot(angles, upper_values,
                linewidth=1.5, linestyle='--',
                color=info['color'], alpha=0.6,
                zorder=2)

        ax.plot(angles, lower_values,
                linewidth=1.5, linestyle='--',
                color=info['color'], alpha=0.6,
                zorder=2)

    setup_radar_axes_80(ax)

    legend = ax.legend(loc='lower right', bbox_to_anchor=(1.55, -0.02),
                       fontsize=18, framealpha=0.95, edgecolor='gray')
    for text in legend.get_texts():
        text.set_fontfamily('Arial')

    fig.text(0.5, 0.02, 'Solid lines = mean; Dashed lines = ± 1 SD',
             ha='center', fontsize=12, style='italic', fontfamily='Arial')

    fig.text(0.5, 0.95, 'NEGATIVE Fragments: Pathogen-Specific Property Profiles',
             ha='center', fontsize=20, fontweight='bold', fontfamily='Arial')
    fig.text(0.5, 0.91, 'Comparison of mean ± SD across all 8 properties',
             ha='center', fontsize=16, fontfamily='Arial')

    output_path = OUTPUT_DIR / 'single_pathogen_NEGATIVE_overlay_radar_with_range.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  [OK] {output_path.name}")
    return output_path


def main():
    print("=" * 60)
    print("REGENERATING OVERLAY PLOTS WITH 80% RADIAL LIMIT")
    print("=" * 60)
    print(f"Output: {OUTPUT_DIR}")
    print(f"Radial limit: {RADIAL_LIMIT}%\n")

    create_positive_overlay_with_range()
    create_negative_overlay_with_range()

    print("\n" + "=" * 60)
    print("COMPLETE!")
    print("=" * 60)


if __name__ == '__main__':
    main()
