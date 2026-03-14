#!/usr/bin/env python3
"""
Phase 2 — Visualizations for GSE44201 / GPL6848
=================================================
Generates:
  figures/pca_before_norm.png
  figures/pca_after_norm.png
  figures/volcano_8Gy_vs_0Gy.png
  figures/heatmap_top50_genes.png
  figures/pca_before_norm.html (interactive)
  figures/pca_after_norm.html  (interactive)
  figures/volcano_8Gy_vs_0Gy.html (interactive)

All data loaded from data/ directory. No facts invented.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer

ROOT = Path(__file__).parent
DATA = ROOT / "data"
FIG  = ROOT / "figures"
FIG.mkdir(exist_ok=True)

DOSE_PALETTE = {
    0.0: "#4878CF",   # blue
    0.5: "#6ACC65",   # green
    2.0: "#D65F5F",   # red
    5.0: "#B47CC7",   # purple
    8.0: "#C4AD66",   # gold
}
TIMEPOINT_MARKERS = {6: "o", 24: "^"}


def _pca_2d(df_probes_x_samples: pd.DataFrame, meta: pd.DataFrame,
             title: str, fname_stem: str):
    """df_probes_x_samples: probes(genes) × samples. Handles NaN via imputation."""
    arr = df_probes_x_samples.values.T          # samples × features
    if np.isnan(arr).any():
        arr = KNNImputer(n_neighbors=5).fit_transform(arr)

    arr = StandardScaler().fit_transform(arr)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(arr)
    ev = pca.explained_variance_ratio_ * 100

    pca_df = pd.DataFrame({
        "PC1": coords[:, 0], "PC2": coords[:, 1],
        "sample_id": df_probes_x_samples.columns,
    })
    pca_df = pca_df.merge(
        meta[["sample_id", "dose_Gy", "timepoint_hr", "donor_id"]],
        on="sample_id", how="left"
    )

    # ── Matplotlib static ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    for dose in sorted(pca_df["dose_Gy"].unique()):
        for tp in sorted(pca_df["timepoint_hr"].unique()):
            sub = pca_df[(pca_df["dose_Gy"] == dose) & (pca_df["timepoint_hr"] == tp)]
            ax.scatter(sub["PC1"], sub["PC2"],
                       c=DOSE_PALETTE.get(dose, "gray"),
                       marker=TIMEPOINT_MARKERS.get(tp, "o"),
                       s=90, edgecolors="white", linewidths=0.5,
                       label=f"{dose}Gy {tp}hr" if len(sub) else None,
                       alpha=0.9, zorder=3)

    ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)", color="white", fontsize=12)
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}%)", color="white", fontsize=12)
    ax.set_title(title, color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    legend = ax.legend(fontsize=7, ncol=2, framealpha=0.2,
                        facecolor="#333", labelcolor="white",
                        title="Dose/Timepoint",
                        title_fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / f"{fname_stem}.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()

    # ── Plotly interactive ─────────────────────────────────────────────────
    pca_df["dose_label"] = pca_df["dose_Gy"].astype(str) + " Gy"
    fig_px = px.scatter(
        pca_df, x="PC1", y="PC2",
        color="dose_label", symbol="timepoint_hr",
        symbol_map={6: "circle", 24: "triangle-up"},
        hover_data=["sample_id", "donor_id", "dose_Gy", "timepoint_hr"],
        title=title,
        labels={"PC1": f"PC1 ({ev[0]:.1f}%)", "PC2": f"PC2 ({ev[1]:.1f}%)"},
        template="plotly_dark",
        color_discrete_sequence=px.colors.qualitative.Vivid,
    )
    fig_px.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
    fig_px.write_html(str(FIG / f"{fname_stem}.html"))

    print(f"  Saved {fname_stem}.png + .html  (PC1={ev[0]:.1f}%, PC2={ev[1]:.1f}%)")
    return ev


def plot_pca_before_norm(meta: pd.DataFrame):
    print("\n── PCA (before normalization) ──")
    expr_raw_filtered = pd.read_csv(DATA / "expression_raw.csv", index_col=0)
    # Keep only samples present in filtered metadata
    common = [c for c in expr_raw_filtered.columns if c in meta["sample_id"].values]
    expr_raw_filtered = expr_raw_filtered[common]
    _pca_2d(expr_raw_filtered, meta,
            "PCA — Before Normalization (raw probe intensities)",
            "pca_before_norm")


def plot_pca_after_norm(meta: pd.DataFrame):
    print("\n── PCA (after normalization) ──")
    expr_norm = pd.read_csv(DATA / "expression_normalized.csv", index_col=0)
    _pca_2d(expr_norm, meta,
            "PCA — After Quantile Normalization",
            "pca_after_norm")


def plot_volcano(meta: pd.DataFrame):
    print("\n── Volcano plot (8 Gy vs 0 Gy) ──")
    de = pd.read_csv(DATA / "de_results.csv")
    sub = de[de["contrast"] == "8.0Gy_vs_0Gy"].copy()
    sub["-log10_adj_p"] = -np.log10(sub["adj_pvalue"].clip(lower=1e-300))

    # Color categories
    def categorize(row):
        if row["adj_pvalue"] < 0.05 and row["logFC"] > 0.5:
            return "Up (adj_p<0.05)"
        elif row["adj_pvalue"] < 0.05 and row["logFC"] < -0.5:
            return "Down (adj_p<0.05)"
        else:
            return "NS"

    sub["cat"] = sub.apply(categorize, axis=1)
    cat_colors = {
        "Up (adj_p<0.05)":   "#e74c3c",
        "Down (adj_p<0.05)": "#3498db",
        "NS":                 "#555",
    }
    counts = sub["cat"].value_counts()
    print(f"    Up/Down/NS: {counts.to_dict()}")

    # Static
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    for cat, color in cat_colors.items():
        d = sub[sub["cat"] == cat]
        ax.scatter(d["logFC"], d["-log10_adj_p"],
                   c=color, alpha=0.6, s=18, label=f"{cat} (n={len(d)})", rasterized=True)

    # Label top 15 genes
    top15 = sub.nlargest(15, "-log10_adj_p")
    for _, row in top15.iterrows():
        ax.annotate(row["gene"], (row["logFC"], row["-log10_adj_p"]),
                    fontsize=6, color="white", alpha=0.85,
                    xytext=(3, 3), textcoords="offset points")

    ax.axhline(-np.log10(0.05), color="#f39c12", linestyle="--", lw=1, alpha=0.8)
    ax.axvline(0.5,  color="#aaa", linestyle=":", lw=0.8)
    ax.axvline(-0.5, color="#aaa", linestyle=":", lw=0.8)

    ax.set_xlabel("log2 Fold Change (8 Gy vs 0 Gy)", color="white", fontsize=12)
    ax.set_ylabel("-log10(adj. p-value)", color="white", fontsize=12)
    ax.set_title("Volcano Plot — 8 Gy vs 0 Gy", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#444")

    legend = ax.legend(fontsize=9, framealpha=0.2, facecolor="#333", labelcolor="white")
    plt.tight_layout()
    plt.savefig(FIG / "volcano_8Gy_vs_0Gy.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()

    # Interactive
    fig_px = px.scatter(
        sub, x="logFC", y="-log10_adj_p", color="cat",
        hover_data=["gene", "logFC", "pvalue", "adj_pvalue"],
        title="Volcano Plot — 8 Gy vs 0 Gy",
        template="plotly_dark",
        color_discrete_map=cat_colors,
        labels={"logFC": "log2FC (8Gy vs 0Gy)", "-log10_adj_p": "-log10(adj. p)"},
    )
    fig_px.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="#f39c12",
                     annotation_text="adj_p=0.05", annotation_font_color="#f39c12")
    fig_px.write_html(str(FIG / "volcano_8Gy_vs_0Gy.html"))
    print(f"  Saved volcano_8Gy_vs_0Gy.png + .html")


def plot_heatmap(meta: pd.DataFrame):
    print("\n── Heatmap (top 50 DE genes) ──")
    top50 = pd.read_csv(DATA / "top50_genes.csv")
    genes = top50["gene"].tolist()

    expr_top = pd.read_csv(DATA / "expression_top5000.csv", index_col=0)
    genes_present = [g for g in genes if g in expr_top.index]
    mat = expr_top.loc[genes_present]

    # Column ordering: sort by dose then timepoint
    col_meta = meta.set_index("sample_id")[["dose_Gy", "timepoint_hr", "donor_id"]]
    col_meta = col_meta.loc[col_meta.index.isin(mat.columns)]
    col_order = col_meta.sort_values(["timepoint_hr", "dose_Gy"]).index
    mat = mat[[c for c in col_order if c in mat.columns]]

    # Column colors for dose
    dose_lut = {d: c for d, c in DOSE_PALETTE.items()}
    tp_lut = {6: "#e74c3c", 24: "#3498db"}

    col_colors_dose = pd.Series(
        [dose_lut.get(col_meta.loc[s, "dose_Gy"], "#888") for s in mat.columns],
        index=mat.columns, name="Dose"
    )
    col_colors_tp = pd.Series(
        [tp_lut.get(col_meta.loc[s, "timepoint_hr"], "#888") for s in mat.columns],
        index=mat.columns, name="Timepoint"
    )
    col_colors = pd.concat([col_colors_dose, col_colors_tp], axis=1)

    g = sns.clustermap(
        mat, col_cluster=False, row_cluster=True,
        col_colors=col_colors,
        cmap="RdBu_r", center=0,
        figsize=(14, 10), linewidths=0,
        cbar_kws={"shrink": 0.5, "label": "Normalized Expression"},
        dendrogram_ratio=(0.12, 0.05),
        yticklabels=1,
    )
    g.fig.patch.set_facecolor("#1e1e2e")
    g.ax_heatmap.set_facecolor("#1e1e2e")
    g.ax_heatmap.set_xlabel("Samples (sorted by timepoint, dose)", color="white")
    g.ax_heatmap.tick_params(axis="y", labelsize=6, colors="white")
    g.ax_heatmap.tick_params(axis="x", labelsize=5, colors="white", rotation=90)
    g.fig.suptitle("Top 50 DE Genes — Heatmap", color="white",
                   fontsize=13, fontweight="bold", y=1.01)

    # Dose legend
    legend_patches = [mpatches.Patch(color=c, label=f"{d} Gy")
                      for d, c in DOSE_PALETTE.items()]
    tp_patches = [mpatches.Patch(color="#e74c3c", label="6 hr"),
                  mpatches.Patch(color="#3498db", label="24 hr")]
    g.fig.legend(handles=legend_patches + tp_patches,
                 loc="lower right", fontsize=7, ncol=2,
                 facecolor="#333", labelcolor="white", framealpha=0.4)

    plt.savefig(FIG / "heatmap_top50_genes.png", dpi=150, bbox_inches="tight",
                facecolor="#1e1e2e")
    plt.close()
    print(f"  Saved heatmap_top50_genes.png  ({len(genes_present)} genes × {mat.shape[1]} samples)")


def main():
    print("=" * 50)
    print("PHASE 2 — VISUALIZATIONS")
    print("=" * 50)

    meta = pd.read_csv(DATA / "metadata.csv")

    plot_pca_before_norm(meta)
    plot_pca_after_norm(meta)
    plot_volcano(meta)
    plot_heatmap(meta)

    print(f"\nAll figures saved to {FIG}/")
    saved = list(FIG.iterdir())
    for f in sorted(saved):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
