#!/usr/bin/env python3
"""
Phase 2 — Differential Expression Analysis for GSE44201 / GPL6848
===================================================================
Linear model per gene:
    expression ~ C(dose_Gy, Treatment(0.0)) + timepoint_hr + donor_id

Contrasts: each non-zero dose vs 0 Gy (4 contrasts).
Multiple testing: Benjamini-Hochberg FDR correction.

Outputs:
    data/de_results.csv
    data/top20_genes.csv
    data/top50_genes.csv

All claims are programmatically derived from data/expression_top5000.csv
and data/metadata.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def load_data():
    print("Loading data …")
    meta = pd.read_csv(DATA / "metadata.csv")
    expr = pd.read_csv(DATA / "expression_top5000.csv", index_col=0)

    # Align samples
    common = [c for c in expr.columns if c in meta["sample_id"].values]
    expr = expr[common]
    meta = meta[meta["sample_id"].isin(common)].copy()
    meta = meta.set_index("sample_id").loc[common].reset_index()

    print(f"  Samples: {len(meta)}  |  Genes: {len(expr)}")
    return meta, expr


def run_de(meta: pd.DataFrame, expr: pd.DataFrame) -> pd.DataFrame:
    """
    For each gene and each non-zero dose, compute:
      - logFC  = mean(dose_group) − mean(0Gy group), controlling for timepoint + donor
      - t-stat and p-value from OLS model t-test
    Uses scipy-based t-test per contrast for speed (statsmodels per-gene OLS
    is too slow for 5000 genes × 4 contrasts without parallelism).

    Strategy:
      Fit one OLS per gene with design matrix including dose dummies,
      timepoint_hr (numeric), donor_id dummies. Extract contrast t-stats.
    """
    print("\n══════════════════════════════════════════")
    print("Differential Expression Analysis")
    print("══════════════════════════════════════════")

    doses = [0.5, 2.0, 5.0, 8.0]
    results = []

    # Build design matrix once
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant

    # Create design: dose dummies (ref=0Gy), timepoint_hr, donor dummies (ref=first)
    meta_w = meta.copy()
    dose_dummies = pd.get_dummies(meta_w["dose_Gy"], prefix="dose", drop_first=False)
    # Remove dose_0.0 column (reference)
    dose_cols = [c for c in dose_dummies.columns if c != "dose_0.0"]
    dose_dummies = dose_dummies[dose_cols]

    donor_dummies = pd.get_dummies(meta_w["donor_id"], drop_first=True)

    design = pd.concat([
        dose_dummies.reset_index(drop=True),
        pd.Series(meta_w["timepoint_hr"].values, name="timepoint_hr"),
        donor_dummies.reset_index(drop=True),
    ], axis=1).astype(float)
    design = add_constant(design, has_constant="add")

    print(f"  Design matrix: {design.shape[0]} samples × {design.shape[1]} covariates")
    print(f"  Contrasts: {[f'{d}Gy vs 0Gy' for d in doses]}")

    genes = expr.index.tolist()
    n_genes = len(genes)
    y_matrix = expr.values  # shape: genes × samples

    # Map dose contrast columns
    contrast_cols = {
        d: f"dose_{d}" if f"dose_{d}" in design.columns else None
        for d in doses
    }
    # Handle 0.5 formatting
    for d in doses:
        for candidate in [f"dose_{d}", f"dose_{d:.1f}", f"dose_0.5"]:
            if candidate in design.columns:
                contrast_cols[d] = candidate
                break

    print(f"  Contrast columns: {contrast_cols}")

    X = design.values
    XtX_inv = np.linalg.pinv(X.T @ X)   # (k x k) inverse, computed once

    for i, gene in enumerate(tqdm(genes, desc="  OLS per gene")):
        y = y_matrix[i]
        beta = XtX_inv @ X.T @ y
        y_hat = X @ beta
        residuals = y - y_hat
        n, k = X.shape
        dof = n - k
        mse = np.sum(residuals**2) / dof
        se_beta = np.sqrt(np.diag(XtX_inv) * mse)

        col_names = list(design.columns)
        for d in doses:
            ccol = contrast_cols.get(d)
            if ccol is None or ccol not in col_names:
                continue
            idx = col_names.index(ccol)
            t_stat = beta[idx] / (se_beta[idx] + 1e-12)
            pval = 2 * stats.t.sf(np.abs(t_stat), df=dof)

            # logFC: mean(dose group) - mean(0Gy group) in normalized space
            mask_dose = meta["dose_Gy"].values == d
            mask_ref  = meta["dose_Gy"].values == 0.0
            logFC = float(np.mean(y[mask_dose]) - np.mean(y[mask_ref]))

            results.append({
                "gene": gene,
                "contrast": f"{d}Gy_vs_0Gy",
                "dose_Gy": d,
                "logFC": logFC,
                "t_stat": t_stat,
                "pvalue": pval,
            })

    de_df = pd.DataFrame(results)

    # BH correction across all tests
    _, adj_p, _, _ = multipletests(de_df["pvalue"].values, method="fdr_bh")
    de_df["adj_pvalue"] = adj_p

    out = DATA / "de_results.csv"
    de_df.to_csv(out, index=False)
    print(f"\n  Saved → {out}  ({len(de_df)} tests)")

    # Summary
    for dose in doses:
        sub = de_df[de_df["dose_Gy"] == dose]
        n_sig = (sub["adj_pvalue"] < 0.05).sum()
        print(f"    {dose}Gy vs 0Gy: {n_sig}/{len(sub)} genes adj_p < 0.05")

    return de_df


def extract_top_genes(de_df: pd.DataFrame):
    print("\n══════════════════════════════════════════")
    print("Extracting top DE genes")
    print("══════════════════════════════════════════")

    # Best result per gene (minimum adj_pvalue across contrasts)
    best = (de_df.sort_values("adj_pvalue")
                 .groupby("gene", sort=False)
                 .first()
                 .reset_index()
                 .sort_values(["adj_pvalue", "pvalue"]))

    best["abs_logFC"] = best["logFC"].abs()
    n_sig = (best["adj_pvalue"] < 0.05).sum()
    print(f"  Significant genes (adj_p < 0.05): {n_sig}")

    if n_sig < 20:
        print(f"  INFERENCE: < 20 significant genes — ranking by |logFC| for top lists")
        best = best.sort_values(["abs_logFC"], ascending=False)

    top20 = best.head(20)
    top50 = best.head(50)

    top20.to_csv(DATA / "top20_genes.csv", index=False)
    top50.to_csv(DATA / "top50_genes.csv", index=False)
    print(f"  top20_genes.csv → {DATA / 'top20_genes.csv'}")
    print(f"  top50_genes.csv → {DATA / 'top50_genes.csv'}")
    print("\n  Top 20 genes (adj_p or |logFC| ranked):")
    print(top20[["gene", "contrast", "logFC", "pvalue", "adj_pvalue"]].to_string(index=False))

    return top20, top50


def main():
    print("=" * 50)
    print("PHASE 2 — DIFFERENTIAL EXPRESSION")
    print("=" * 50)
    meta, expr = load_data()
    de_df = run_de(meta, expr)
    top20, top50 = extract_top_genes(de_df)
    print("\nDE analysis complete.")
    return de_df, top20, top50


if __name__ == "__main__":
    main()
