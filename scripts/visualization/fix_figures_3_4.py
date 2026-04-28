"""
Fix Figure 3 (ECBD UMAP labels) and Figure 4 (contraction bar chart overlaps).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "revision_story_work", "deliverables", "figures_new")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})

PATHOGEN_NAMES = {"SA": "$\\it{S.\\ aureus}$", "EC": "$\\it{E.\\ coli}$", "CA": "$\\it{C.\\ albicans}$"}
PATHOGEN_COLORS = {"SA": "#DC143C", "EC": "#1E90FF", "CA": "#228B22"}


# ============================================================
# FIGURE 3: ECBD vs Training Chemical Space (FIXED LABELS)
# ============================================================
def make_figure3():
    csv_path = os.path.join(BASE, "revision_story_work", "figure1_dataset_space_embedding.csv")
    df = pd.read_csv(csv_path)

    pathogens = ["SA", "EC", "CA"]
    overlap_counts = {"SA": "65/52,954", "EC": "67/43,831", "CA": "57/28,100"}

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for idx, p in enumerate(pathogens):
        ax = axes[idx]
        sub = df[df["pathogen"] == p]
        train = sub[sub["dataset"] == "training_input"]
        valid = sub[sub["dataset"] == "clean_validation"]

        # Plot points
        ax.scatter(train["x"], train["y"], c="#2C7FB8", alpha=0.3, s=15,
                   marker="o", label="Training", zorder=2, rasterized=True)
        ax.scatter(valid["x"], valid["y"], c="#D94841", alpha=0.4, s=20,
                   marker="^", label="ECBD external test set", zorder=3, rasterized=True)

        # KDE contours for training
        try:
            xy_train = np.vstack([train["x"].values, train["y"].values])
            kde_train = gaussian_kde(xy_train, bw_method=0.3)
            xmin, xmax = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            pad = 0.05
            xr = xmax - xmin
            yr = ymax - ymin
            xmin -= pad * xr; xmax += pad * xr
            ymin -= pad * yr; ymax += pad * yr
            xx, yy = np.mgrid[xmin:xmax:100j, ymin:ymax:100j]
            positions = np.vstack([xx.ravel(), yy.ravel()])
            z_train = np.reshape(kde_train(positions), xx.shape)
            ax.contour(xx, yy, z_train, levels=3, colors="#1A5276", linewidths=1.5,
                       alpha=0.7, zorder=4)
        except Exception:
            pass

        # KDE contours for validation
        try:
            xy_valid = np.vstack([valid["x"].values, valid["y"].values])
            kde_valid = gaussian_kde(xy_valid, bw_method=0.3)
            z_valid = np.reshape(kde_valid(positions), xx.shape)
            ax.contour(xx, yy, z_valid, levels=3, colors="#922B21", linewidths=1.5,
                       alpha=0.7, zorder=4)
        except Exception:
            pass

        # Styling
        ax.set_title(PATHOGEN_NAMES[p], fontsize=14)
        ax.set_xlabel("UMAP-1", fontsize=14)
        if idx == 0:
            ax.set_ylabel("UMAP-2", fontsize=14)
        else:
            ax.set_ylabel("")
        ax.set_xticks([])
        ax.set_yticks([])

        # Overlap annotation
        ax.text(0.05, 0.05, f"Exact overlap: {overlap_counts[p]}",
                transform=ax.transAxes, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="gray", alpha=0.9))

    # Shared legend at bottom — FIXED LABELS
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2C7FB8",
               markersize=8, label="Training Input"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#D94841",
               markersize=8, label="ECBD external test set"),
        Line2D([0], [0], color="#1A5276", linewidth=1.5, label="Training density"),
        Line2D([0], [0], color="#922B21", linewidth=1.5, label="ECBD density"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), frameon=True, framealpha=0.9)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out_path = os.path.join(OUT, "Figure3_ECBD_vs_training_UMAP.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ============================================================
# FIGURE 4: Fragment Universe Contraction (FIXED LAYOUT)
# ============================================================
def make_figure4():
    # Hard-coded data as specified
    data = {
        "SA": {"baseline": 188769, "cheminfo": 127412, "xai": 13291,
               "med_baseline": 1, "med_cheminfo": 1, "med_xai": 9},
        "EC": {"baseline": 155495, "cheminfo": 70829, "xai": 8086,
               "med_baseline": 1, "med_cheminfo": 1, "med_xai": 10},
        "CA": {"baseline": 96829, "cheminfo": 38758, "xai": 4525,
               "med_baseline": 1, "med_cheminfo": 1, "med_xai": 10},
    }

    pathogens = ["SA", "EC", "CA"]
    sets_order = ["baseline", "cheminfo", "xai"]
    set_labels = {"baseline": "Baseline", "cheminfo": "ChemInf-Active",
                  "xai": "XAI-Prioritized"}
    set_colors = {"baseline": "#9AA0A6", "cheminfo": "#E69F00", "xai": "#1D3557"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    x = np.arange(len(pathogens))
    width = 0.25

    # LEFT panel: Fragment counts (log scale)
    for i, s in enumerate(sets_order):
        vals = [data[p][s] for p in pathogens]
        bars = ax1.bar(x + i * width, vals, width, label=set_labels[s],
                       color=set_colors[s], edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, vals):
            # Place number labels just above bars, no rotation
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.08,
                     f"{v:,}", ha="center", va="bottom", fontsize=8.5)

    # NO diagonal arrows — just put fold-reduction as text between baseline and xai bars
    for j, p in enumerate(pathogens):
        base = data[p]["baseline"]
        xai_val = data[p]["xai"]
        fold = base / xai_val
        # Place fold text above the group, centered
        mid_x = x[j] + width  # center of the 3-bar group
        ax1.text(mid_x, base * 2.0, f"{fold:.0f}$\\times$ reduction",
                 ha="center", va="bottom", fontsize=10, fontweight="bold",
                 color="#1D3557")

    ax1.set_yscale("log")
    ax1.set_ylabel("Number of Unique Fragments")
    ax1.set_xticks(x + width)
    ax1.set_xticklabels([PATHOGEN_NAMES[p] for p in pathogens])
    ax1.set_ylim(top=ax1.get_ylim()[1] * 8)  # extra headroom for labels
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax1.set_title("Fragment Universe Size", fontsize=14, fontweight="bold")
    # Legend outside data area
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=10)

    # RIGHT panel: Median support
    for i, s in enumerate(sets_order):
        med_key = f"med_{s}"
        vals = [data[p][med_key] for p in pathogens]
        bars = ax2.bar(x + i * width, vals, width, label=set_labels[s],
                       color=set_colors[s], edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f"{v:.0f}", ha="center", va="bottom", fontsize=10)

    ax2.set_ylabel("Median Support (compounds per fragment)")
    ax2.set_xticks(x + width)
    ax2.set_xticklabels([PATHOGEN_NAMES[p] for p in pathogens])
    ax2.set_ylim(top=14)  # headroom so labels don't clip
    ax2.set_title("Fragment Reuse (Median Support)", fontsize=14, fontweight="bold")
    # Legend in upper left — safe since bars are small (max 10)
    ax2.legend(loc="upper left", framealpha=0.9, fontsize=10)

    plt.tight_layout(pad=1.5)
    out_path = os.path.join(OUT, "Figure4_fragment_universe_contraction.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    print("Generating Figure 3 (fixed labels)...")
    make_figure3()
    print("Generating Figure 4 (fixed layout)...")
    make_figure4()
    print("Done.")
