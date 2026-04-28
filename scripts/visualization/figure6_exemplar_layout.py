"""
Generate Figure 6 layout guide: 7-row x 3-column grid of exemplar compounds
with their top 2 attributed fragments, drawn with RDKit.
"""

import csv
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import numpy as np
from PIL import Image
from io import BytesIO

from rdkit import Chem
from rdkit.Chem import Draw

# ── paths ──────────────────────────────────────────────────────────────
BASE = Path(r"C:\Users\uqaonawo\OneDrive - The University of Queensland\Desktop\fragments_analysis")
CSV_PATH = BASE / "revision_story_work" / "deliverables" / "tables" / "Figure6_exemplar_compounds.csv"
FIG_OUT = BASE / "revision_story_work" / "deliverables" / "figures_new" / "Figure6_exemplar_layout.png"
TXT_OUT = BASE / "revision_story_work" / "deliverables" / "tables" / "Figure6_layout_guide.txt"

# ── category display config (order + colour) ──────────────────────────
CAT_CONFIG = {
    "S. aureus only":            {"color": "#DC143C", "short": "S. aureus only"},
    "E. coli only":              {"color": "#1E90FF", "short": "E. coli only"},
    "C. albicans only":          {"color": "#228B22", "short": "C. albicans only"},
    "SA+EC dual":                {"color": "#800080", "short": "SA + EC dual"},
    "SA+CA dual":                {"color": "#FF8C00", "short": "SA + CA dual"},
    "EC+CA dual":                {"color": "#00CED1", "short": "EC + CA dual"},
    "Triple active (SA+EC+CA)":  {"color": "#000000", "short": "Triple active"},
}

MOL_IMG_SIZE = (300, 250)


def smiles_to_image(smi, size=MOL_IMG_SIZE):
    """Return a PIL Image of the molecule, or a placeholder on failure."""
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is not None:
        img = Draw.MolToImage(mol, size=size, kekulize=True)
        return img
    # placeholder
    img = Image.new("RGB", size, "white")
    from PIL import ImageDraw, ImageFont
    d = ImageDraw.Draw(img)
    d.rectangle([2, 2, size[0]-3, size[1]-3], outline="grey", width=2)
    wrapped = textwrap.fill(smi or "(empty)", width=28)
    d.text((10, 10), f"Parse failed:\n{wrapped}", fill="red")
    return img


def read_csv(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def build_figure(rows):
    n_rows = len(rows)
    fig_h = 3.4 * n_rows + 1.5          # tall figure
    fig = plt.figure(figsize=(14, fig_h), facecolor="white")

    # outer grid: one row per compound, 4 columns (label | compound | frag1 | frag2)
    outer = gridspec.GridSpec(
        n_rows + 1, 4,
        width_ratios=[0.22, 1, 1, 1],
        height_ratios=[0.12] + [1] * n_rows,
        hspace=0.35, wspace=0.08,
        left=0.02, right=0.98, top=0.97, bottom=0.01,
    )

    # ── column headers ─────────────────────────────────────────────────
    headers = ["", "Compound", "Top Fragment", "2nd Fragment"]
    for ci, hdr in enumerate(headers):
        ax = fig.add_subplot(outer[0, ci])
        ax.axis("off")
        if hdr:
            ax.text(0.5, 0.2, hdr, ha="center", va="center",
                    fontsize=14, fontweight="bold")

    # ── rows ───────────────────────────────────────────────────────────
    for ri, row in enumerate(rows):
        cat = row["Category"]
        cfg = CAT_CONFIG.get(cat, {"color": "black", "short": cat})

        # --- col 0: category label ---
        ax_lab = fig.add_subplot(outer[ri + 1, 0])
        ax_lab.axis("off")
        ax_lab.text(
            0.5, 0.55, cfg["short"],
            ha="center", va="center",
            fontsize=11, fontweight="bold",
            color=cfg["color"],
            rotation=0,
            wrap=True,
        )

        # --- col 1: compound ---
        ax_comp = fig.add_subplot(outer[ri + 1, 1])
        ax_comp.axis("off")
        img_comp = smiles_to_image(row["Compound_SMILES"])
        ax_comp.imshow(img_comp, aspect="auto")
        caption = (
            f"{row['Compound_ChEMBL_ID']}\n"
            f"MIC: {row['MIC_info']}\n"
            f"Pred: {row['Prediction_Score']}"
        )
        ax_comp.set_title(caption, fontsize=8, pad=2, loc="center",
                          color=cfg["color"])

        # --- col 2: fragment 1 ---
        ax_f1 = fig.add_subplot(outer[ri + 1, 2])
        ax_f1.axis("off")
        img_f1 = smiles_to_image(row["Top_Fragment_1_SMILES"])
        ax_f1.imshow(img_f1, aspect="auto")
        cap_f1 = f"Attr: {row['Top_Fragment_1_Attribution']}  |  MW: {row['Top_Fragment_1_MW']}"
        ax_f1.set_title(cap_f1, fontsize=8, pad=2)

        # --- col 3: fragment 2 ---
        ax_f2 = fig.add_subplot(outer[ri + 1, 3])
        ax_f2.axis("off")
        img_f2 = smiles_to_image(row["Top_Fragment_2_SMILES"])
        ax_f2.imshow(img_f2, aspect="auto")
        cap_f2 = f"Attr: {row['Top_Fragment_2_Attribution']}  |  MW: {row['Top_Fragment_2_MW']}"
        ax_f2.set_title(cap_f2, fontsize=8, pad=2)

    fig.savefig(str(FIG_OUT), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Figure saved: {FIG_OUT}")


def build_text_guide(rows):
    lines = []
    lines.append("=" * 110)
    lines.append("Figure 6 — Exemplar Compound Layout Guide")
    lines.append("=" * 110)
    lines.append("")
    hdr = f"{'Category':<28} {'ChEMBL ID':<16} {'Compound SMILES':<52} {'Frag1 SMILES':<44} {'Frag2 SMILES'}"
    lines.append(hdr)
    lines.append("-" * 160)
    for r in rows:
        cat_short = CAT_CONFIG.get(r["Category"], {}).get("short", r["Category"])
        lines.append(
            f"{cat_short:<28} {r['Compound_ChEMBL_ID']:<16} "
            f"{r['Compound_SMILES']:<52} "
            f"{r['Top_Fragment_1_SMILES']:<44} "
            f"{r['Top_Fragment_2_SMILES']}"
        )
        lines.append(
            f"{'':28} {'':16} "
            f"MIC: {r['MIC_info']:<47} "
            f"Attr: {r['Top_Fragment_1_Attribution']:<5} MW: {r['Top_Fragment_1_MW']:<10} "
            f"Attr: {r['Top_Fragment_2_Attribution']:<5} MW: {r['Top_Fragment_2_MW']}"
        )
        lines.append(
            f"{'':28} {'':16} "
            f"Pred: {r['Prediction_Score']}"
        )
        lines.append("")
    lines.append("=" * 110)

    with open(TXT_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Text guide saved: {TXT_OUT}")


def main():
    rows = read_csv(CSV_PATH)
    # sort into canonical category order
    cat_order = list(CAT_CONFIG.keys())
    rows.sort(key=lambda r: cat_order.index(r["Category"]) if r["Category"] in cat_order else 99)

    print(f"Read {len(rows)} rows from CSV")
    for r in rows:
        print(f"  {r['Category']}: {r['Compound_ChEMBL_ID']}")

    build_figure(rows)
    build_text_guide(rows)
    print("Done.")


if __name__ == "__main__":
    main()
