"""Generate corrected Figure 2 flowchart for ACS Infectious Diseases manuscript."""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(14, 18))
ax.set_xlim(0, 14)
ax.set_ylim(0, 18)
ax.set_aspect('equal')
ax.axis('off')

# Color scheme
TEAL = '#2E8B8B'
TEAL_LIGHT = '#B2DFDB'
CREAM = '#FFF8E1'
CREAM_BORDER = '#D4A017'
WHITE = '#FFFFFF'
RED = '#DC143C'
BLUE = '#1E90FF'
GREEN = '#228B22'
GREY = '#F5F5F5'
GREY_BORDER = '#9E9E9E'

def draw_box(ax, x, y, w, h, title, lines, color=TEAL_LIGHT, border=TEAL,
             title_size=9, text_size=8, bold_title=True, rounded=True):
    """Draw a rounded rectangle box with title and text lines."""
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.15" if rounded else "square,pad=0.05",
                         facecolor=color, edgecolor=border, linewidth=1.5)
    ax.add_patch(box)

    n_lines = len(lines)
    total_text_lines = 1 + n_lines
    line_spacing = min(0.28, h / (total_text_lines + 1.5))

    top_y = y + h/2 - line_spacing * 1.0

    ax.text(x, top_y, title, ha='center', va='center',
            fontsize=title_size, fontweight='bold' if bold_title else 'normal',
            fontfamily='Arial')

    for i, line in enumerate(lines):
        ly = top_y - (i + 1) * line_spacing
        fs = text_size
        fw = 'normal'
        fc = 'black'
        if isinstance(line, tuple):
            line, fs, fw, fc = line
        ax.text(x, ly, line, ha='center', va='center',
                fontsize=fs, fontweight=fw, color=fc, fontfamily='Arial')

def draw_diamond(ax, x, y, w, h, text, color=CREAM, border=CREAM_BORDER):
    """Draw a diamond shape."""
    diamond = plt.Polygon([
        (x, y + h/2), (x + w/2, y), (x, y - h/2), (x - w/2, y)
    ], facecolor=color, edgecolor=border, linewidth=1.5)
    ax.add_patch(diamond)
    ax.text(x, y, text, ha='center', va='center',
            fontsize=9, fontweight='bold', fontfamily='Arial')

def arrow(ax, x1, y1, x2, y2, color='black', style='->', lw=1.5):
    """Draw an arrow between two points."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw))

def arrow_dashed(ax, x1, y1, x2, y2, color='black'):
    """Draw a dashed arrow."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.2,
                               linestyle='dashed'))

# ============================================================
# ROW 1: Training Datasets + RGCN-SME Models (y=17)
# ============================================================
draw_box(ax, 3.5, 17, 4.0, 1.3, 'TRAINING DATASETS',
         ['3 pathogen-specific datasets',
          'SA | EC | CA',
          '68,736 unique compounds'])

draw_box(ax, 10.5, 17, 4.0, 1.3, 'RGCN-SME MODELS',
         ['3 pathogen-specific GCNs',
          '3\u00d75 cross-validation',
          'MIC-based activity labels'])

arrow(ax, 5.5, 17, 8.5, 17)

# ============================================================
# ROW 2: XAI Attribution (y=15.2)
# ============================================================
draw_diamond(ax, 7, 15.2, 2.2, 1.0, 'XAI')

arrow(ax, 10.5, 16.35, 7, 15.7)  # from models down to XAI

# Label on the arrow
ax.text(8.3, 15.95, 'Attribution\nscores', ha='center', va='center',
        fontsize=7, fontstyle='italic', fontfamily='Arial', color='grey')

# ============================================================
# SPLIT: Two arms from XAI
# ============================================================

# Left arm label
ax.text(3.5, 14.55, 'External Validation Arm', ha='center', va='center',
        fontsize=8, fontstyle='italic', fontfamily='Arial', color=GREY_BORDER)

# Right arm label
ax.text(10.5, 14.55, 'Fragment Analysis Arm', ha='center', va='center',
        fontsize=8, fontstyle='italic', fontfamily='Arial', color=GREY_BORDER)

# Arrows from XAI splitting left and right
arrow(ax, 5.9, 15.0, 3.5, 14.1)   # left to ECBD
arrow(ax, 8.1, 15.0, 10.5, 14.1)  # right to full dataset

# ============================================================
# LEFT ARM: ECBD External Validation (x=3.5)
# ============================================================

# ECBD application
draw_box(ax, 3.5, 13.5, 4.0, 1.0, 'ECBD EXTERNAL DATASET',
         ['~101K compounds per pathogen',
          '98% novel scaffolds'],
         color='#E8F5E9', border='#4CAF50')

# AI Filter
draw_box(ax, 3.5, 12.0, 4.0, 1.0, 'AI FILTER',
         ['Ensemble-averaged probability',
          'Optimised thresholds per pathogen'])

arrow(ax, 3.5, 13.0, 3.5, 12.5)

# XAI Filter (Scenario A)
draw_box(ax, 3.5, 10.5, 4.0, 1.0, 'XAI FILTER (Scenario A)',
         ['Unanimous ensemble agreement',
          'Attribution alignment (OR logic)'])

arrow(ax, 3.5, 11.5, 3.5, 11.0)

# Enrichment results
draw_box(ax, 3.5, 9.1, 4.0, 0.8, 'VALIDATION RESULTS',
         ['2\u201320\u00d7 enrichment',
          'Precision improvement over AI alone'],
         color=GREY, border=GREY_BORDER)

arrow(ax, 3.5, 10.0, 3.5, 9.5)

# ============================================================
# RIGHT ARM: Fragment Analysis (x=10.5)
# ============================================================

# Full dataset scope
draw_box(ax, 10.5, 13.5, 4.0, 1.0, 'FULL DATASET',
         ['All compounds per pathogen',
          'Training + Validation + Test'])

# Hierarchical Murcko
draw_box(ax, 10.5, 12.0, 4.0, 1.0, 'HIERARCHICAL MURCKO',
         ['Scaffold decomposition',
          'Substituent extraction'])

arrow(ax, 10.5, 13.0, 10.5, 12.5)

# Fragment Attribution Classification
draw_box(ax, 10.5, 10.5, 4.0, 1.0, 'FRAGMENT CLASSIFICATION',
         ['XAI attribution scores',
          'Positive (>0.1) | Negative (<\u20130.1)'])

arrow(ax, 10.5, 11.5, 10.5, 11.0)

# Activity Classification
draw_box(ax, 10.5, 9.0, 4.0, 1.1, 'ACTIVITY CLASSIFICATION',
         ['Single-pathogen active',
          'Dual-active',
          'Pan-pathogen'])

arrow(ax, 10.5, 10.0, 10.5, 9.55)

# ============================================================
# BOTTOM: Three analysis outputs (y=7.0)
# ============================================================
arrow(ax, 9.2, 8.45, 3.5, 7.6)
arrow(ax, 10.5, 8.45, 10.5, 7.6)
arrow(ax, 11.8, 8.45, 10.5, 7.6)  # merge with middle

# Physicochemical Analysis
draw_box(ax, 3.5, 7.0, 4.0, 1.0, 'PHYSICOCHEMICAL ANALYSIS',
         ['8 molecular descriptors',
          'MW, LogP, TPSA, HBD, HBA,',
          'RotBonds, Rings, Fsp3'],
         title_size=8.5, text_size=7)

arrow(ax, 9.0, 8.45, 7.0, 7.6)

# Statistical Validation
draw_box(ax, 7.0, 7.0, 3.2, 1.0, 'STATISTICAL VALIDATION',
         ['Mann-Whitney U (FDR)',
          "Cohen's d effect size"],
         title_size=8.5, text_size=7)

# Design Framework
draw_box(ax, 10.5, 7.0, 3.2, 1.0, 'DESIGN FRAMEWORK',
         ['SELECT: Property profiles',
          'BRIDGE: Expansion rules'],
         title_size=8.5, text_size=7)

# Arrows from Activity Classification to all three
arrow(ax, 10.5, 8.45, 7.0, 7.55)

# ============================================================
# BOTTOM ROW: Key outputs (y=5.5)
# ============================================================

# Baseline comparison (new addition shown distinctly)
draw_box(ax, 3.5, 5.5, 4.0, 1.0, 'BASELINE COMPARISON',
         ['XAI-selected vs total dataset',
          'fragments (Table 6)'],
         color='#FFEBEE', border=RED, title_size=8.5, text_size=7)

arrow(ax, 3.5, 6.5, 3.5, 6.0)

# Pathogen-specific profiles
draw_box(ax, 7.0, 5.5, 3.2, 1.0, 'PAIRWISE COMPARISONS',
         ['Between-pathogen (Tables 5,8)',
          'Positive vs Negative (Table S8)'],
         color='#FFEBEE', border=RED, title_size=8.5, text_size=7)

arrow(ax, 7.0, 6.5, 7.0, 6.0)

# SELECT rules output
draw_box(ax, 10.5, 5.5, 3.2, 1.0, 'SELECT RULES',
         ['Pathogen-specific',
          'fragment design guidelines'],
         color='#FFEBEE', border=RED, title_size=8.5, text_size=7)

arrow(ax, 10.5, 6.5, 10.5, 6.0)

# ============================================================
# Dashed connection: validation informs fragment analysis
# ============================================================
ax.annotate('', xy=(8.5, 9.0), xytext=(5.5, 9.1),
            arrowprops=dict(arrowstyle='->', color=GREY_BORDER, lw=1.0,
                           linestyle='dotted'))
ax.text(7.0, 9.35, 'validates\ngeneralisability', ha='center', va='center',
        fontsize=6.5, fontstyle='italic', fontfamily='Arial', color=GREY_BORDER)

# ============================================================
# Figure label
# ============================================================
ax.text(7, 4.7,
        'Figure 2. Analytical workflow for XAI-guided fragment analysis of antimicrobial selectivity.',
        ha='center', va='center', fontsize=9, fontstyle='italic', fontfamily='Arial')

plt.tight_layout()
plt.savefig('figures/Figure2_flowchart.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig('figures/Figure2_flowchart.pdf', bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Saved figures/Figure2_flowchart.png and .pdf")
plt.close()
