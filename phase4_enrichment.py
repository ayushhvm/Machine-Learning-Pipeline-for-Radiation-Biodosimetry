#!/usr/bin/env python3
"""
Phase 4 — Pathway Enrichment (GSEApy)
=====================================
Uses gseapy.enrichr to map the 471 significant DE genes
against KEGG, GO Biological Process, and WikiPathways
databases to find overrepresented biological signals.

Outputs:
  results/pathway_enrichment.csv
  figures/enrichment_barplot.png
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import gseapy as gp
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

ROOT    = Path(__file__).parent
DATA    = ROOT / "data"
RESULTS = ROOT / "results"
FIG     = ROOT / "figures"


def main():
    print("=" * 60)
    print("PHASE 4 — PATHWAY ENRICHMENT (GSEAPY / ENRICHR)")
    print("=" * 60)

    de_path = DATA / "de_results.csv"
    if not de_path.exists():
        raise FileNotFoundError(f"Missing {de_path}. Run phase2_de.py first.")

    de = pd.read_csv(de_path)
    
    # Get significant DE genes (across any dose contrast)
    best_per_gene = (de.sort_values("adj_pvalue")
                       .groupby("gene")
                       .first()
                       .reset_index())
    
    sig_genes = best_per_gene[best_per_gene["adj_pvalue"] < 0.05]["gene"].tolist()
    print(f"  Significant genes loaded: {len(sig_genes)}")

    if len(sig_genes) == 0:
        print("  ⚠ No significant genes for enrichment. Exiting.")
        return

    # Define databases
    gene_sets = [
        "KEGG_2021_Human",
        "GO_Biological_Process_2023",
        "WikiPathways_2021_Human"
    ]

    print(f"  Querying Enrichr API for databases: {gene_sets} …")
    try:
        enr = gp.enrichr(gene_list=sig_genes,
                         gene_sets=gene_sets,
                         organism='human',
                         outdir=None,  # don't write default files
                         no_plot=True) # well do our own plot
        res = enr.results
        print(f"  Got {len(res)} pathway hits total.")
    except Exception as e:
        print(f"  ⚠ Enrichr API failed: {e}")
        print("  INFERENCE: API is down or genes unrecognized.")
        return

    # Filter by Adjusted P-value < 0.05
    res_sig = res[res["Adjusted P-value"] < 0.05].copy()
    print(f"  Statistically significant pathways (adj_p < 0.05): {len(res_sig)}")

    if len(res_sig) == 0:
        print("  ⚠ No pathways survived FDR correction. Returning top 20 nominal.")
        res_sig = res.sort_values("P-value").head(20).copy()

    # Sort
    res_sig = res_sig.sort_values("Adjusted P-value")
    
    # Save CSV
    out_csv = RESULTS / "pathway_enrichment.csv"
    res_sig.to_csv(out_csv, index=False)
    print(f"  Saved → {out_csv.name}")

    # Plot top 10
    top10 = res_sig.head(10).copy()
    # Clean up long GO terms e.g. "apoptotic process (GO:0006915)"
    top10["Term_clean"] = top10["Term"].str.replace(r" \(GO:\d+\)$", "", regex=True)
    # Truncate
    top10["Term_clean"] = top10["Term_clean"].apply(lambda x: x[:40] + "..." if len(x) > 40 else x)
    top10["-log10(Adj p)"] = -np.log10(top10["Adjusted P-value"].clip(lower=1e-300))

    # Reverse to put strongest on top of barh
    top10 = top10.iloc[::-1]

    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    sns.barplot(data=top10, x="-log10(Adj p)", y="Term_clean", hue="Gene_set", 
                dodge=False, ax=ax, palette="Set2")

    ax.set_xlabel("-log10(Adjusted p-value)", color="white", fontsize=11)
    ax.set_ylabel("", color="white")
    ax.set_title("Top 10 Enriched Pathways (Enrichr)", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    
    # Significance line at p=0.05
    ax.axvline(-np.log10(0.05), color="#e74c3c", linestyle="--", lw=1.5, zorder=0, label="adj_p = 0.05")
    
    for sp in ax.spines.values(): sp.set_edgecolor("#444")
    ax.legend(facecolor="#333", labelcolor="white", loc="lower right", framealpha=0.6)
    
    plt.tight_layout()
    plot_out = FIG / "enrichment_barplot.png"
    plt.savefig(plot_out, dpi=150, bbox_inches="tight", facecolor="#1e1e2e")
    plt.close()
    print(f"  Saved → {plot_out.name}")
    print("\nPhase 4 Enrichment Complete.")


if __name__ == "__main__":
    main()
