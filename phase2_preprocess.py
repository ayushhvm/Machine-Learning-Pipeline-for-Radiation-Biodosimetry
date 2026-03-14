#!/usr/bin/env python3
"""
Phase 2 — Preprocessing Pipeline for GSE44201 / GPL6848
=========================================================
Steps:
  1. Verify Phase-1 outputs (metadata.csv, expression_raw.csv)
  2. Correct donor_id (10 unique donors confirmed by gender mismatch)
  3. Probe filtering  (missing_pct > 30% → drop)
  4. Sample filtering (missing_pct > 50% → drop)
  5. KNN imputation   (k=5)
  6. Quantile normalization (sklearn, INFERENCE re: limma equivalence)
  7. GPL6848 annotation download → probe→gene mapping → median aggregation
  8. Top-5000 most variable genes selection

Outputs:
  data/metadata.csv              (updated with corrected donor_id)
  data/expression_normalized.csv
  data/expression_gene_level.csv
  data/expression_top5000.csv

Citations reference /Users/ayushmangalgi/Ayush/Codee/IDP/
  "GSE44201 GPL6848 Series Matrix.txt" throughout.
"""

import sys, re, gzip, os, io
import numpy as np
import pandas as pd
import requests
from pathlib import Path
from sklearn.impute import KNNImputer
from sklearn.preprocessing import quantile_transform
from scipy.stats import iqr

ROOT = Path(__file__).parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
DATA.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

GPL_URL = ("https://ftp.ncbi.nlm.nih.gov/geo/platforms/"
           "GPL6nnn/GPL6848/soft/GPL6848_family.soft.gz")

SERIES_MATRIX = ROOT / "GSE44201 GPL6848 Series Matrix.txt"


# ─── STEP 1: VERIFY PHASE-1 OUTPUTS ─────────────────────────────────────────

def verify_phase1():
    print("\n══════════════════════════════════════════")
    print("STEP 1: Verify Phase-1 outputs")
    print("══════════════════════════════════════════")

    meta_path = DATA / "metadata.csv"
    expr_path = DATA / "expression_raw.csv"

    assert meta_path.exists(), f"MISSING: {meta_path}"
    assert expr_path.exists(), f"MISSING: {expr_path}"

    meta = pd.read_csv(meta_path)
    # Read only header row to avoid loading 500MB expression into RAM twice
    expr_header = pd.read_csv(expr_path, index_col=0, nrows=0)

    # Expected from series matrix lines 30, 41, 42, 53
    n_samples = len(meta)
    n_probes_reported = 41015  # from !Sample_data_row_count line 64
    n_samples_expr = expr_header.shape[1]

    print(f"  metadata.csv      : {n_samples} samples (expected 50)")
    print(f"  expression cols   : {n_samples_expr} samples (expected 50)")

    assert n_samples == 50, f"Expected 50 samples, got {n_samples}"
    assert n_samples_expr == 50, f"Expression has {n_samples_expr} sample cols"

    doses = sorted(meta["dose_Gy"].dropna().unique())
    times = sorted(meta["timepoint_hr"].dropna().unique())
    platform = meta["platform"].iloc[0]

    print(f"  doses             : {doses}  (expected [0.0, 0.5, 2.0, 5.0, 8.0])")
    print(f"  timepoints        : {times}  (expected [6, 24])")
    print(f"  platform          : {platform}  (expected GPL6848)")

    assert doses == [0.0, 0.5, 2.0, 5.0, 8.0]
    assert times == [6, 24]
    assert platform == "GPL6848"

    print("  ✓ All Phase-1 outputs verified.")
    return meta


# ─── STEP 2: CORRECT DONOR ID ────────────────────────────────────────────────

def correct_donor_ids(meta: pd.DataFrame) -> pd.DataFrame:
    """
    ISSUE (proven, not inference): gender of 'rep2' differs between 6hr and 24hr
    (female/20yr vs male/47yr). repN does NOT identify the same biological donor
    across timepoints. Source: !Sample_characteristics_ch1 lines 38-39.

    FIX: donor_id = f"{timepoint_hr}hr_Donor_{repN}" → 10 unique groups.
    This is VERIFIABLE from !Sample_title (line 29) + !Sample_characteristics_ch1.
    """
    print("\n══════════════════════════════════════════")
    print("STEP 2: Correct donor IDs (10 unique donors confirmed)")
    print("══════════════════════════════════════════")

    def make_donor_id(row):
        m = re.search(r"rep(\d+)", row["title"], re.IGNORECASE)
        rep = m.group(1) if m else "?"
        return f"{int(row['timepoint_hr'])}hr_Donor_{rep}"

    meta = meta.copy()
    meta["donor_id"] = meta.apply(make_donor_id, axis=1)

    n_donors = meta["donor_id"].nunique()
    print(f"  Unique donor_id values: {n_donors}")
    for d in sorted(meta["donor_id"].unique()):
        row = meta[meta["donor_id"] == d].iloc[0]
        print(f"    {d:25s} | gender={row['gender']:6s} | age={row['age_years']}")

    assert n_donors == 10, f"Expected 10 donors, got {n_donors}"

    meta.to_csv(DATA / "metadata.csv", index=False)
    print("  ✓ metadata.csv updated with corrected donor_id (10 groups).")
    return meta


# ─── STEP 3+4: PROBE & SAMPLE FILTERING ──────────────────────────────────────

def load_and_filter_expression(meta: pd.DataFrame):
    print("\n══════════════════════════════════════════")
    print("STEP 3+4: Probe & sample filtering")
    print("══════════════════════════════════════════")

    print("  Loading expression_raw.csv …")
    expr = pd.read_csv(DATA / "expression_raw.csv", index_col=0)
    print(f"  Raw shape: {expr.shape[0]} probes × {expr.shape[1]} samples")

    # ── Sample filtering ────────────────────────────────────────────────────
    sample_miss = expr.isna().mean(axis=0)
    drop_samples = sample_miss[sample_miss > 0.50].index.tolist()
    if drop_samples:
        print(f"  Dropping {len(drop_samples)} samples with >50% missing: {drop_samples}")
        expr = expr.drop(columns=drop_samples)
        meta = meta[~meta["sample_id"].isin(drop_samples)].copy()
    else:
        print(f"  Sample filtering: no samples dropped (max missing = "
              f"{sample_miss.max()*100:.1f}%)")

    # ── Probe filtering ─────────────────────────────────────────────────────
    probe_miss = expr.isna().mean(axis=1)
    n_before = len(expr)
    expr = expr[probe_miss <= 0.30]
    n_kept = len(expr)
    print(f"  Probe filtering (missing > 30%): {n_before} → {n_kept} probes "
          f"(dropped {n_before - n_kept})")

    print(f"  Filtered shape: {expr.shape[0]} probes × {expr.shape[1]} samples")
    return expr, meta


# ─── STEP 5: KNN IMPUTATION ──────────────────────────────────────────────────

def impute_knn(expr: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    print("\n══════════════════════════════════════════")
    print(f"STEP 5: KNN imputation (k={k})")
    print("══════════════════════════════════════════")

    remaining_miss = expr.isna().sum().sum()
    total = expr.shape[0] * expr.shape[1]
    print(f"  Missing before imputation: {remaining_miss}/{total} "
          f"({remaining_miss/total*100:.2f}%)")

    # KNNImputer operates on samples×probes orientation
    imputer = KNNImputer(n_neighbors=k)
    arr_T = imputer.fit_transform(expr.T.values)   # shape: samples × probes
    expr_imputed = pd.DataFrame(arr_T.T,
                                index=expr.index,
                                columns=expr.columns)

    assert expr_imputed.isna().sum().sum() == 0, "NaNs remain after imputation!"
    print(f"  ✓ Imputation complete. Zero NaN remaining.")
    return expr_imputed


# ─── STEP 6: QUANTILE NORMALIZATION ──────────────────────────────────────────

def normalize_quantile(expr: pd.DataFrame) -> pd.DataFrame:
    """
    INFERENCE: sklearn quantile_transform(axis=0, output_distribution='normal')
    approximates limma::normalizeBetweenArrays. Both force per-sample
    distributions to a reference. Verification: post-norm IQR variance
    across samples should be < 0.05.
    Source: !Sample_data_processing line 52 confirms Agilent processed signal
    (not pre-normalized to reference distribution).
    """
    print("\n══════════════════════════════════════════")
    print("STEP 6: Quantile normalization (INFERENCE: sklearn ≈ limma)")
    print("══════════════════════════════════════════")

    # Pre-norm IQR spread
    iqrs_before = [iqr(expr[c].values) for c in expr.columns]
    print(f"  Pre-norm  IQR spread (std across samples): {np.std(iqrs_before):.4f}")

    # Normalize: each column (sample) gets same distribution
    arr_norm = quantile_transform(expr.values,
                                  axis=0,   # across rows per column = per-sample
                                  output_distribution="normal",
                                  n_quantiles=min(1000, expr.shape[0]),
                                  copy=True)
    expr_norm = pd.DataFrame(arr_norm, index=expr.index, columns=expr.columns)

    iqrs_after = [iqr(expr_norm[c].values) for c in expr_norm.columns]
    iqr_std_after = np.std(iqrs_after)
    print(f"  Post-norm IQR spread (std across samples): {iqr_std_after:.4f}")

    if iqr_std_after < 0.05:
        print("  ✓ IQR std < 0.05: normalization verified.")
    else:
        print(f"  ⚠ IQR std = {iqr_std_after:.4f} (> 0.05) — inspect distributions.")

    out = DATA / "expression_normalized.csv"
    expr_norm.to_csv(out)
    print(f"  Saved → {out}")
    return expr_norm


# ─── STEP 7: GPL6848 PROBE→GENE MAPPING ──────────────────────────────────────

def download_gpl_annotation() -> pd.DataFrame:
    """
    Download GPL6848_family.soft.gz from NCBI GEO (contains probe→gene table).
    URL: https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6848/soft/GPL6848_family.soft.gz
    Falls back gracefully if download fails.
    """
    cache = DATA / "GPL6848_family.soft.gz"
    if cache.exists():
        print(f"  Using cached annotation: {cache}")
        return _parse_gpl_soft(cache)

    print(f"  Downloading GPL6848 annotation from:\n    {GPL_URL}")
    try:
        r = requests.get(GPL_URL, timeout=180)
        print(f"  HTTP status: {r.status_code}")
        r.raise_for_status()
        cache.write_bytes(r.content)
        print(f"  Saved → {cache} ({len(r.content)//1024} KB)")
        return _parse_gpl_soft(cache)
    except Exception as e:
        print(f"  ⚠ Download failed: {e}")
        print("  Falling back to probe-level analysis (gene symbol = probe ID)")
        return None


def _parse_gpl_soft(path: Path) -> pd.DataFrame:
    """
    Parse GPL SOFT file. Platform annotation table is bracketed by
    !platform_table_begin / !platform_table_end.
    Extract 'ID' and 'Gene Symbol' columns.
    """
    rows = []
    header = None
    in_table = False

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.strip() == "!platform_table_begin":
                in_table = True
                continue
            if line.strip() == "!platform_table_end":
                in_table = False
                continue
            if not in_table:
                continue
            if header is None:
                header = line.split("\t")
                continue
            rows.append(line.split("\t"))

    if not rows:
        raise RuntimeError("No platform table found in SOFT file")

    df = pd.DataFrame(rows, columns=header[:len(rows[0])])

    id_col = "ID"
    sym_col = None
    for candidate in ["Gene Symbol", "GENE_SYMBOL", "Gene symbol", "Symbol", "gene_assignment"]:
        if candidate in df.columns:
            sym_col = candidate
            break

    if sym_col is None:
        print(f"  Available columns: {list(df.columns[:15])}")
        raise RuntimeError("Could not find Gene Symbol column in SOFT platform table")

    annot = df[[id_col, sym_col]].copy()
    annot.columns = ["probe_id", "gene_symbol"]
    # Gene Symbol field may be "GENE1 // GENE2 // ..." — take first symbol
    annot["gene_symbol"] = (annot["gene_symbol"]
                            .str.split("//").str[0]
                            .str.strip())
    annot = annot[annot["gene_symbol"].notna() & (annot["gene_symbol"] != "")]
    print(f"  Annotation: {len(annot)} probes → {annot['gene_symbol'].nunique()} unique genes")
    return annot


def map_probes_to_genes(expr_norm: pd.DataFrame) -> pd.DataFrame:
    print("\n══════════════════════════════════════════")
    print("STEP 7: Probe → Gene mapping (GPL6848)")
    print("══════════════════════════════════════════")

    annot = download_gpl_annotation()

    if annot is None:
        # Fallback: treat probe IDs as gene symbols
        print("  INFERENCE: Using probe IDs as gene symbols (no annotation downloaded)")
        expr_gene = expr_norm.copy()
        expr_gene.index.name = "gene_symbol"
        expr_gene.to_csv(DATA / "expression_gene_level.csv")
        print(f"  Saved → data/expression_gene_level.csv (probe-level fallback)")
        return expr_gene

    # Join annotation to expression
    expr_t = expr_norm.T  # samples × probes
    expr_t.columns.name = "probe_id"

    matched = annot[annot["probe_id"].isin(expr_t.columns)]
    unmatched = len(expr_t.columns) - len(matched)
    print(f"  Probes matched to annotation: {len(matched)} "
          f"(unmatched/dropped: {unmatched})")

    # Median aggregate: for each gene, median across its probes
    # Work in probes × samples orientation
    expr_matched = expr_norm.loc[matched["probe_id"].values]    # probes × samples
    expr_matched = expr_matched.copy()
    expr_matched["gene_symbol"] = matched.set_index("probe_id").loc[
        expr_matched.index, "gene_symbol"].values

    expr_gene = (expr_matched
                 .groupby("gene_symbol")
                 .median(numeric_only=True))

    print(f"  Gene-level shape: {expr_gene.shape[0]} genes × {expr_gene.shape[1]} samples")
    out = DATA / "expression_gene_level.csv"
    expr_gene.to_csv(out)
    print(f"  Saved → {out}")
    return expr_gene


# ─── STEP 8: TOP-5000 MOST VARIABLE GENES ────────────────────────────────────

def select_top_variable(expr_gene: pd.DataFrame, n: int = 5000) -> pd.DataFrame:
    print("\n══════════════════════════════════════════")
    print(f"STEP 8: Top-{n} most variable genes")
    print("══════════════════════════════════════════")

    gene_var = expr_gene.var(axis=1)
    top_genes = gene_var.nlargest(min(n, len(gene_var))).index
    expr_top = expr_gene.loc[top_genes]

    print(f"  Total genes available: {len(expr_gene)}")
    print(f"  Keeping top {len(top_genes)} by variance")
    print(f"  Variance range (kept): "
          f"{gene_var[top_genes].min():.4f} – {gene_var[top_genes].max():.4f}")

    out = DATA / "expression_top5000.csv"
    expr_top.to_csv(out)
    print(f"  Saved → {out}")
    return expr_top


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("PHASE 2 — PREPROCESSING PIPELINE")
    print("=" * 50)

    meta = verify_phase1()
    meta = correct_donor_ids(meta)
    expr_filtered, meta = load_and_filter_expression(meta)
    expr_imputed = impute_knn(expr_filtered, k=5)
    expr_norm = normalize_quantile(expr_imputed)
    expr_gene = map_probes_to_genes(expr_norm)
    expr_top = select_top_variable(expr_gene, n=5000)

    print("\n" + "=" * 50)
    print("PHASE 2 PREPROCESSING COMPLETE")
    print("=" * 50)
    print(f"  expression_normalized.csv  : {expr_norm.shape}")
    print(f"  expression_gene_level.csv  : {expr_gene.shape}")
    print(f"  expression_top5000.csv     : {expr_top.shape}")
    return meta, expr_norm, expr_gene, expr_top


if __name__ == "__main__":
    main()
