"""
Create Figure 2 flowchart: simplified version without bottom analysis boxes.
Dark green color scheme, publication quality.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Colors
DARK_GREEN = '#1B4332'
LIGHT_GREEN = '#D8F3DC'
BORDER_GREEN = '#2D6A4F'
ARROW_GREEN = '#2D6A4F'
WHITE = '#FFFFFF'

fig, ax = plt.subplots(figsize=(10, 14))
ax.set_xlim(0, 10)
ax.set_ylim(0, 14)
ax.axis('off')
fig.patch.set_facecolor(WHITE)


def draw_box(ax, x, y, w, h, title, lines, shadow=True, line_props=None):
    """Draw a rounded rectangle with title and description.

    line_props: optional list of dicts with extra text kwargs per line.
    """
    if shadow:
        ax.add_patch(FancyBboxPatch(
            (x + 0.06, y - 0.06), w, h,
            boxstyle="round,pad=0.15",
            facecolor='#B0B0B0', edgecolor='none', alpha=0.25, zorder=1
        ))
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.15",
        facecolor=LIGHT_GREEN, edgecolor=BORDER_GREEN, linewidth=1.8, zorder=2
    ))
    cx = x + w / 2
    title_y = y + h - 0.45
    ax.text(cx, title_y, title, fontsize=13, fontweight='bold',
            color=DARK_GREEN, ha='center', va='center', zorder=3,
            fontfamily='sans-serif')
    for i, line in enumerate(lines):
        extra = {}
        if line_props and i < len(line_props) and line_props[i]:
            extra = line_props[i]
        ax.text(cx, title_y - (i + 1) * 0.35, line, fontsize=13,
                color=DARK_GREEN, ha='center', va='center', zorder=3,
                fontfamily='sans-serif', **extra)


def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=ARROW_GREEN, lw=2),
                zorder=2)


# ---- Layout constants ----
top_w, top_h = 5.0, 1.4
top_x = 2.5
top_y = 12.2

box_w = 4.2
box_h = 1.4
box_h_tall = 1.7
row_gap = 0.55

left_cx = 2.3
right_cx = 7.7
left_x = left_cx - box_w / 2
right_x = right_cx - box_w / 2

# Row y-positions (top of box)
r1 = top_y - 2.4
r2 = r1 - box_h_tall - row_gap
r3 = r2 - box_h - row_gap
r4 = r3 - box_h - row_gap

# ---- Top box ----
draw_box(ax, top_x, top_y, top_w, top_h,
         "DATASET & MODELS",
         ["S. aureus  |  E. coli  |  C. albicans",
          "68,736 unique compounds"],
         line_props=[
             {'fontstyle': 'italic'},
             {'fontweight': 'bold'},
         ])

# ---- Split arrows (L-shaped: vertical down, then horizontal, then vertical to box) ----
tcx = top_x + top_w / 2  # 5.0
mid_y = top_y - 0.75  # midpoint for the horizontal segment

# Left: vertical down, horizontal left, vertical down
ax.annotate('', xy=(tcx, mid_y), xytext=(tcx, top_y),
            arrowprops=dict(arrowstyle='-', color=ARROW_GREEN, lw=2), zorder=2)
ax.annotate('', xy=(left_cx, mid_y), xytext=(tcx, mid_y),
            arrowprops=dict(arrowstyle='-', color=ARROW_GREEN, lw=2), zorder=2)
ax.annotate('', xy=(left_cx, r1 + box_h_tall), xytext=(left_cx, mid_y),
            arrowprops=dict(arrowstyle='->', color=ARROW_GREEN, lw=2), zorder=2)

# Right: shared vertical, horizontal right, vertical down
ax.annotate('', xy=(right_cx, mid_y), xytext=(tcx, mid_y),
            arrowprops=dict(arrowstyle='-', color=ARROW_GREEN, lw=2), zorder=2)
ax.annotate('', xy=(right_cx, r1 + box_h_tall), xytext=(right_cx, mid_y),
            arrowprops=dict(arrowstyle='->', color=ARROW_GREEN, lw=2), zorder=2)

# Branch labels on horizontal segments
ax.text((tcx + left_cx) / 2, mid_y + 0.18, "External Validation", fontsize=12,
        fontstyle='italic', color=DARK_GREEN, ha='center', va='bottom',
        fontfamily='sans-serif')
ax.text((tcx + right_cx) / 2, mid_y + 0.18, "Fragment Analysis", fontsize=12,
        fontstyle='italic', color=DARK_GREEN, ha='center', va='bottom',
        fontfamily='sans-serif')

# ---- Left branch ----
draw_box(ax, left_x, r1, box_w, box_h_tall,
         "ECBD EXTERNAL DATASET",
         ["~100K compounds", "per pathogen"])

draw_box(ax, left_x, r2, box_w, box_h,
         "AI FILTER",
         ["Ensemble averaged probability",
          "Optimal threshold per pathogen"])

draw_box(ax, left_x, r3, box_w, box_h,
         "XAI FILTER (SCENARIO A)",
         ["Consensus ensemble agreement",
          "Prediction-explanation agreement"])

draw_box(ax, left_x, r4, box_w, box_h,
         "VALIDATION RESULT",
         ["5\u201320\u00d7 Enrichment for XAI",
          "compared to baseline"])

draw_arrow(ax, left_cx, r1, left_cx, r2 + box_h)
draw_arrow(ax, left_cx, r2, left_cx, r3 + box_h)
draw_arrow(ax, left_cx, r3, left_cx, r4 + box_h)

# ---- Right branch ----
draw_box(ax, right_x, r1, box_w, box_h_tall,
         "RELIABLE COMPOUNDS",
         ["Correct predictions (TP/TN)",
          "Consensus ensemble vote",
          "XAI alignment verified"])

draw_box(ax, right_x, r2, box_w, box_h,
         "FRAGMENT EXTRACTION",
         ["Hierarchical Murcko decomposition",
          "Scaffold & substituent fragments"])

draw_box(ax, right_x, r3, box_w, box_h,
         "FRAGMENT CLASSIFICATION",
         ["XAI-guided decomposition",
          "Positive (> +0.1) & Negative (< \u22120.1)"])

draw_box(ax, right_x, r4, box_w, box_h,
         "ACTIVITY CLASSIFICATION",
         ["Single-pathogen",
          "Dual-active, Pan-pathogen"])

draw_arrow(ax, right_cx, r1, right_cx, r2 + box_h)
draw_arrow(ax, right_cx, r2, right_cx, r3 + box_h)
draw_arrow(ax, right_cx, r3, right_cx, r4 + box_h)

# ---- Save ----
outpath = r"C:\Users\uqaonawo\OneDrive - The University of Queensland\Desktop\fragments_analysis\revision_story_work\deliverables\figures_new\Figure2_flowchart_simplified.png"
fig.savefig(outpath, dpi=300, bbox_inches='tight', facecolor=WHITE, pad_inches=0.3)
plt.close()
print(f"Saved: {outpath}")
