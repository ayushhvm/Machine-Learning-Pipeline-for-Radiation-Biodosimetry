#!/usr/bin/env python3
"""
Phase 4 — Model Interpretation (SHAP)
=====================================
Loads the `best_model.pkl` Random Forest model and computes
SHAP (SHapley Additive exPlanations) values to interpret
the exact feature importance and directionality for the
top radiation-response genes.

Outputs:
  figures/shap_summary.png
  figures/shap_bar.png
  results/shap_importance.csv
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

ROOT    = Path(__file__).parent
DATA    = ROOT / "data"
RESULTS = ROOT / "results"
FIG     = ROOT / "figures"


def main():
    print("=" * 60)
    print("PHASE 4 — MODEL INTERPRETATION (SHAP)")
    print("=" * 60)

    pkl_path = RESULTS / "best_model.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"Missing {pkl_path}. Run phase3_train.py first.")

    with open(pkl_path, "rb") as f:
        bundle = pickle.load(f)

    rf_model     = bundle["model"]
    scaler       = bundle["scaler"]
    genes        = bundle["feature_genes"]
    dose_classes = bundle["dose_classes"]

    # Load feature data
    expr_top = pd.read_csv(DATA / "expression_top5000.csv", index_col=0)
    meta = pd.read_csv(DATA / "metadata.csv")

    common = [c for c in expr_top.columns if c in meta["sample_id"].values]
    expr_X = expr_top.loc[genes, common].T.values  # Shape: (50 samples, 100 features)
    
    # Scale exactly as during training
    X_scaled = scaler.transform(expr_X)
    
    print(f"  Model       : {type(rf_model).__name__}")
    print(f"  Features    : {len(genes)} genes")
    print(f"  Classes     : {dose_classes}")

    # Compute SHAP values
    print("  Computing SHAP TreeExplainer values …")
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_scaled)
    # shap_values shape for multiclass RF: (50 samples, 100 features, 5 classes)
    
    # Check shape to handle different shap versions
    if isinstance(shap_values, list):
        # shap < 0.45 returns list of (samples, features) per class
        shap_values_array = np.stack(shap_values, axis=-1)
    else:
        # newer shap returns array (samples, features, classes)
        shap_values_array = shap_values

    # Aggregate global feature importance = mean(|SHAP|) across all samples and classes
    # shape: (features,)
    mean_abs_shap = np.abs(shap_values_array).mean(axis=(0, 2))
    
    df_imp = pd.DataFrame({
        "gene": genes,
        "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False)
    
    imp_path = RESULTS / "shap_importance.csv"
    df_imp.to_csv(imp_path, index=False)
    print(f"  Saved → {imp_path}")
    print("\n  Top 10 Genes by SHAP Importance:")
    print(df_imp.head(10).to_string(index=False))

    # --- PLOTTING ---
    plt.style.use('dark_background')
    
    # 1. SHAP Bar Plot (Multiclass)
    # Average across samples for each class
    # class_shaps is a list of (features,) arrays
    class_shaps = [np.abs(shap_values_array[:, :, i]).mean(axis=0) for i in range(len(dose_classes))]
    
    # Top 20 genes
    top20_genes = df_imp["gene"].head(20).tolist()
    top20_idx = [genes.index(g) for g in top20_genes]
    
    fig, ax = plt.subplots(figsize=(8, 10))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    bottoms = np.zeros(20)
    colors = ["#4878CF", "#6ACC65", "#D65F5F", "#B47CC7", "#C4AD66"] # matching earlier palette
    
    # Reverse order for plotting (highest at top)
    plot_genes = top20_genes[::-1]
    plot_idx = top20_idx[::-1]

    for i, dose in enumerate(dose_classes):
        vals = class_shaps[i][plot_idx]
        ax.barh(plot_genes, vals, left=bottoms, color=colors[i], label=f"{dose} Gy")
        bottoms += vals

    ax.set_xlabel("mean(|SHAP value|) (average impact on model output magnitude)", color="white")
    ax.set_title("Top 20 Genes — Multiclass SHAP Feature Importance", color="white", fontweight="bold")
    ax.tick_params(colors="white")
    for sp in ax.spines.values(): sp.set_edgecolor("#444")
    ax.legend(title="Dose Class", facecolor="#333", labelcolor="white", framealpha=0.6)
    
    plt.tight_layout()
    bar_out = FIG / "shap_bar.png"
    plt.savefig(bar_out, dpi=150, bbox_inches="tight", facecolor="#1e1e2e")
    plt.close()
    print(f"  Saved → {bar_out.name}")

    # 2. SHAP Beeswarm Plot (for highest dose 8.0 Gy vs rest)
    highest_dose_idx = len(dose_classes) - 1 # assumed sorted [0, 0.5, 2, 5, 8]
    shap_highest = shap_values_array[:, :, highest_dose_idx] # (50 samples, 100 features)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("#1e1e2e")
    
    # Recreate the Explanation object for the new shap API beeswarm
    exp = shap.Explanation(values=shap_highest, 
                           data=X_scaled, 
                           feature_names=genes)
    
    # The beeswarm handles its own coloring/background partially, so we override carefully
    shap.plots.beeswarm(exp, max_display=20, show=False)
    
    fig = plt.gcf()
    ax = plt.gca()
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")
    ax.tick_params(colors="white")
    ax.set_xlabel("SHAP value (impact on predicting 8.0 Gy)", color="white")
    ax.set_title("SHAP Beeswarm — Impact on 8.0 Gy Prediction", color="white", fontweight="bold")
    
    for sp in ax.spines.values(): sp.set_edgecolor("#444")
    
    # The colorbar is a separate axis created by SHAP
    for child in fig.get_children():
        if isinstance(child, plt.Axes) and child is not ax:
            child.tick_params(colors="white")
            child.set_ylabel("Feature value", color="white")
            
    plt.tight_layout()
    bee_out = FIG / "shap_summary.png"
    plt.savefig(bee_out, dpi=150, bbox_inches="tight", facecolor="#1e1e2e")
    plt.close()
    print(f"  Saved → {bee_out.name}")
    print("\nPhase 4 Interpretation Complete.")

if __name__ == "__main__":
    main()
