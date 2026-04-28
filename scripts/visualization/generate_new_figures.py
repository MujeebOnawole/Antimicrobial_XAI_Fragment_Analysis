"""
Generate 3 publication-quality figures for ACS Infectious Diseases manuscript.
- Figure 3: ECBD vs Training Chemical Space (UMAP with density contours)
- Figure 4: Fragment Universe Contraction Bar Chart
- Figure 5: XAI-Prioritized Fragment Map Per Pathogen
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

# Paths
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "revision_story_work", "deliverables", "figures_new")
os.makedirs(OUT, exist_ok=True)

# Common settings
plt.rcParams.update({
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
# FIGURE 4: Fragment Universe Contraction Bar Chart
# ============================================================
def make_figure4():
    csv_path = os.path.join(BASE, "revision_story_work", "deliverables", "tables",
                            "fragment_set_comparison_summary.csv")
    df = pd.read_csv(csv_path)

    pathogens = ["SA", "EC", "CA"]
    sets_order = ["baseline", "cheminfo_active", "xai_prioritized"]
    set_labels = {"baseline": "Baseline", "cheminfo_active": "ChemInf-Active",
                  "xai_prioritized": "XAI-Prioritized"}
    set_colors = {"baseline": "#9AA0A6", "cheminfo_active": "#E69F00",
                  "xai_prioritized": "#1D3557"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    x = np.arange(len(pathogens))
    width = 0.25

    # LEFT panel: Fragment counts (log scale)
    for i, s in enumerate(sets_order):
        vals = [df[(df["pathogen"] == p) & (df["fragment_set"] == s)]["rows"].values[0]
                for p in pathogens]
        bars = ax1.bar(x + i * width, vals, width, label=set_labels[s],
                       color=set_colors[s], edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.15,
                     f"{v:,}", ha="center", va="bottom", fontsize=9, rotation=0)

    # Fold-reduction annotations
    for j, p in enumerate(pathogens):
        base = df[(df["pathogen"] == p) & (df["fragment_set"] == "baseline")]["rows"].values[0]
        xai = df[(df["pathogen"] == p) & (df["fragment_set"] == "xai_prioritized")]["rows"].values[0]
        fold = base / xai
        # Place annotation above the baseline bar
        ax1.annotate(f"{fold:.0f}$\\times$",
                     xy=(x[j] + 2 * width, xai * 1.15),
                     xytext=(x[j] + width, base * 2.5),
                     fontsize=11, fontweight="bold", color="#1D3557",
                     ha="center",
                     arrowprops=dict(arrowstyle="->", color="#1D3557", lw=1.5))

    ax1.set_yscale("log")
    ax1.set_ylabel("Number of Unique Fragments")
    ax1.set_xticks(x + width)
    ax1.set_xticklabels([PATHOGEN_NAMES[p] for p in pathogens])
    ax1.legend(loc="upper right", framealpha=0.9)
    ax1.set_ylim(top=ax1.get_ylim()[1] * 5)
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax1.set_title("Fragment Universe Size", fontsize=14, fontweight="bold")

    # RIGHT panel: Median support
    for i, s in enumerate(sets_order):
        vals = [df[(df["pathogen"] == p) & (df["fragment_set"] == s)]["median_support"].values[0]
                for p in pathogens]
        bars = ax2.bar(x + i * width, vals, width, label=set_labels[s],
                       color=set_colors[s], edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f"{v:.0f}", ha="center", va="bottom", fontsize=10)

    ax2.set_ylabel("Median Support (compounds per fragment)")
    ax2.set_xticks(x + width)
    ax2.set_xticklabels([PATHOGEN_NAMES[p] for p in pathogens])
    ax2.legend(loc="upper left", framealpha=0.9)
    ax2.set_title("Fragment Reuse (Median Support)", fontsize=14, fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(OUT, "Figure4_fragment_universe_contraction.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ============================================================
# FIGURE 3: ECBD vs Training Chemical Space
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
                   marker="^", label="ECBD Validation", zorder=3, rasterized=True)

        # KDE contours for training
        try:
            xy_train = np.vstack([train["x"].values, train["y"].values])
            kde_train = gaussian_kde(xy_train, bw_method=0.3)
            xmin, xmax = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            # Expand limits slightly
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

    # Shared legend at bottom
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2C7FB8",
               markersize=8, label="Training Input"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#D94841",
               markersize=8, label="ECBD Validation"),
        Line2D([0], [0], color="#1A5276", linewidth=1.5, label="Training density"),
        Line2D([0], [0], color="#922B21", linewidth=1.5, label="Validation density"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), frameon=True, framealpha=0.9)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out_path = os.path.join(OUT, "Figure3_ECBD_vs_training_UMAP.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ============================================================
# FIGURE 5: XAI-Prioritized Fragment Map Per Pathogen
# ============================================================
def make_figure5():
    csv_path = os.path.join(BASE, "revision_story_work", "fragment_story_outputs",
                            "fragment_space_coordinates.csv")
    df = pd.read_csv(csv_path)

    pathogens = ["SA", "EC", "CA"]
    counts = {p: len(df[df["pathogen_code"] == p]) for p in pathogens}
    subtitle = {
        "SA": f"$\\it{{S.\\ aureus}}$ (n={counts['SA']:,})",
        "EC": f"$\\it{{E.\\ coli}}$ (n={counts['EC']:,})",
        "CA": f"$\\it{{C.\\ albicans}}$ (n={counts['CA']:,})",
    }

    markers = {"scaffold": "o", "substituent": "s"}

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for idx, p in enumerate(pathogens):
        ax = axes[idx]
        sub = df[df["pathogen_code"] == p].copy()

        # Scale point sizes: min=10, max=100
        app = sub["total_appearances"].values.astype(float)
        if app.max() > app.min():
            sizes = 10 + 90 * (app - app.min()) / (app.max() - app.min())
        else:
            sizes = np.full_like(app, 30.0)

        color = PATHOGEN_COLORS[p]

        for ftype, marker in markers.items():
            mask = sub["fragment_type"] == ftype
            if mask.any():
                ax.scatter(sub.loc[mask, "umap_x"], sub.loc[mask, "umap_y"],
                           s=sizes[mask.values], c=color, alpha=0.5, marker=marker,
                           edgecolors="none", zorder=2, rasterized=True)

        ax.set_title(subtitle[p], fontsize=14)
        ax.set_xlabel("UMAP-1", fontsize=14)
        if idx == 0:
            ax.set_ylabel("UMAP-2", fontsize=14)
        else:
            ax.set_ylabel("")
        ax.set_xticks([])
        ax.set_yticks([])

    # Shared legend: fragment type + size scale
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markersize=8, label="Scaffold"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="gray",
               markersize=8, label="Substituent"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markersize=5, label="Low support"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markersize=8, label="Medium support"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markersize=12, label="High support"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.02), frameon=True, framealpha=0.9)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out_path = os.path.join(OUT, "Figure5_XAI_fragment_map.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ============================================================
if __name__ == "__main__":
    print("Generating Figure 4: Fragment Universe Contraction...")
    make_figure4()
    print("Generating Figure 3: ECBD vs Training UMAP...")
    make_figure3()
    print("Generating Figure 5: XAI Fragment Map...")
    make_figure5()
    print("All figures generated.")
