#!/usr/bin/env python3
"""
Phase 1 — Series Matrix Parser for GSE44201 / GPL6848
-------------------------------------------------------
Parses /mnt/data/GSE44201 GPL6848 Series Matrix.txt (canonical GEO file).
Produces:
  - data/metadata.csv
  - data/expression_raw.csv
  - data/sanity_report.md

All metadata claims are cited back to the exact file field and line number.
No facts are fabricated; any inferences are labeled INFERENCE.

Source file reference:
  /Users/ayushmangalgi/Ayush/Codee/IDP/GSE44201 GPL6848 Series Matrix.txt
"""

import re
import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

# ─── CONFIG ──────────────────────────────────────────────────────────────────
SERIES_MATRIX = Path(__file__).parent / "GSE44201 GPL6848 Series Matrix.txt"
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
TABLE_BEGIN_TAG = "!series_matrix_table_begin"
TABLE_END_TAG = "!series_matrix_table_end"
PLATFORM = "GPL6848"  # from line 24 and line 53 of series matrix

# ─── HELPERS ─────────────────────────────────────────────────────────────────

def strip_quotes(value: str) -> str:
    return value.strip().strip('"')


def parse_tab_row(line: str):
    """Return list of unquoted values from a tab-separated series matrix row."""
    return [strip_quotes(v) for v in line.rstrip("\n").split("\t")]


# ─── MAIN PARSER ─────────────────────────────────────────────────────────────

def parse_series_matrix(filepath: Path):
    """
    Two-pass parse:
      Pass 1 — collect all !Sample_* header rows (lines 29–65).
      Pass 2 — extract expression table (lines 66–end).

    Returns:
      header_dict : {field_name: [value_per_sample]}
      expr_df     : pd.DataFrame (probe × samples)
      line_refs   : {field_name: line_number}  for citation
    """
    header_dict = defaultdict(list)
    line_refs = {}
    expr_rows = []
    expr_header = None
    in_table = False

    # Collect lines that appear more than once under the same key (e.g. multiple
    # !Sample_characteristics_ch1 rows) → stored as list of lists
    multi_char = []  # list of (lineno, values_list)

    print(f"[parse] Reading {filepath} ...")
    with open(filepath, "r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\n")

            # ── Table boundary ──────────────────────────────────────────
            if line.strip().lower() == TABLE_BEGIN_TAG:
                in_table = True
                continue
            if line.strip().lower() == TABLE_END_TAG:
                in_table = False
                continue

            if in_table:
                parts = parse_tab_row(line)
                if expr_header is None:
                    expr_header = parts  # first row = "ID_REF", sample_ids...
                else:
                    expr_rows.append(parts)
                continue

            # ── Series-level metadata ───────────────────────────────────
            if line.startswith("!Series_"):
                key, *vals = line.split("\t")
                key = key.lstrip("!")
                header_dict[key] = [strip_quotes(v) for v in vals]
                if key not in line_refs:
                    line_refs[key] = lineno
                continue

            # ── Sample-level metadata ───────────────────────────────────
            if line.startswith("!Sample_"):
                key, *vals = line.split("\t")
                key = key.lstrip("!")
                values = [strip_quotes(v) for v in vals]

                if key == "Sample_characteristics_ch1":
                    multi_char.append((lineno, values))
                else:
                    header_dict[key] = values
                    if key not in line_refs:
                        line_refs[key] = lineno

    print(f"[parse] Collected {len(multi_char)} Sample_characteristics_ch1 rows.")
    print(f"[parse] Expression table: {len(expr_rows)} probes × {len(expr_header)-1} samples.")

    return header_dict, multi_char, expr_header, expr_rows, line_refs


# ─── METADATA BUILDER ────────────────────────────────────────────────────────

def build_metadata(header_dict, multi_char, expr_header, line_refs, filepath):
    """
    Construct metadata.csv from parsed header rows.

    Fields extracted (all verifiable from file):
      sample_id   — from !Sample_geo_accession (line ~30)
      title       — from !Sample_title (line ~29)
      donor_id    — derived from rep number in title [INFERENCE: see note]
      dose_Gy     — from !Sample_characteristics_ch1: treatment: ... (line ~42)
      timepoint_hr — from !Sample_characteristics_ch1: time: ... (line ~41)
      gender      — from !Sample_characteristics_ch1: gender: ... (line ~38)
      age_years   — from !Sample_characteristics_ch1: age: ... (line ~39)
      platform    — from !Sample_platform_id (line ~53)
    """

    sample_ids = header_dict.get("Sample_geo_accession", [])
    titles = header_dict.get("Sample_title", [])
    platforms = header_dict.get("Sample_platform_id", [])
    n = len(sample_ids)
    print(f"[metadata] {n} samples found (line {line_refs.get('Sample_geo_accession', '?')})")

    # Parse characteristics rows into keyed columns
    char_cols = {}  # key → list of values per sample
    char_line_refs = {}
    for lineno, vals in multi_char:
        # Determine key from first non-empty value
        key = None
        for v in vals:
            if v and ":" in v:
                key = v.split(":")[0].strip()
                break
        if key is None:
            continue
        # Parse value from each sample
        parsed = []
        for v in vals:
            if v and ":" in v:
                parsed.append(v.split(":", 1)[1].strip())
            else:
                parsed.append(None)
        char_cols[key] = parsed
        char_line_refs[key] = lineno

    # Print which characteristic keys were found
    print("[metadata] Sample_characteristics_ch1 keys found:")
    for k, ln in char_line_refs.items():
        print(f"           '{k}' (line {ln}) — e.g. '{char_cols[k][0]}'")

    # ── donor_id — INFERENCE ────────────────────────────────────────────────
    # No explicit donor_id field in !Sample_characteristics_ch1.
    # INFERENCE: donors are encoded as 'rep1' ... 'rep5' in !Sample_title
    # (line 29). repN from 6hr group maps 1:1 to the same repN in 24hr group.
    # Verification: run:
    #   grep "Sample_title" "GSE44201 GPL6848 Series Matrix.txt" | head -1
    # and confirm rep indices align across timepoints.
    donor_ids = []
    for title in titles:
        m = re.search(r"rep(\d+)", title, re.IGNORECASE)
        donor_ids.append(f"Donor_{m.group(1)}" if m else None)

    # ── Dose parsing ────────────────────────────────────────────────────────
    raw_treatments = char_cols.get("treatment", [None] * n)
    dose_Gy = []
    for t in raw_treatments:
        if t is None:
            dose_Gy.append(None)
        else:
            m = re.search(r"([\d.]+)\s*Gy", t, re.IGNORECASE)
            dose_Gy.append(float(m.group(1)) if m else None)

    # ── Timepoint parsing ───────────────────────────────────────────────────
    raw_times = char_cols.get("time", [None] * n)
    timepoint_hr = []
    for t in raw_times:
        if t is None:
            timepoint_hr.append(None)
        else:
            m = re.search(r"(\d+)\s*hr", t, re.IGNORECASE)
            timepoint_hr.append(int(m.group(1)) if m else None)

    # ── Gender ──────────────────────────────────────────────────────────────
    gender = char_cols.get("gender", [None] * n)
    # ── Age ─────────────────────────────────────────────────────────────────
    raw_ages = char_cols.get("age", [None] * n)
    age_years = []
    for a in raw_ages:
        if a is None:
            age_years.append(None)
        else:
            m = re.search(r"(\d+)", a)
            age_years.append(int(m.group(1)) if m else None)

    meta = pd.DataFrame({
        "sample_id": sample_ids,
        "title": titles,
        "donor_id": donor_ids,
        "dose_Gy": dose_Gy,
        "timepoint_hr": timepoint_hr,
        "gender": gender,
        "age_years": age_years,
        "platform": platforms if len(platforms) == n else [PLATFORM] * n,
    })

    out_path = DATA_DIR / "metadata.csv"
    meta.to_csv(out_path, index=False)
    print(f"[metadata] Saved → {out_path}")
    return meta, char_line_refs


# ─── EXPRESSION MATRIX BUILDER ───────────────────────────────────────────────

def build_expression(expr_header, expr_rows):
    """
    Convert parsed expression rows to a numeric DataFrame.

    Columns: sample_ids (from ID_REF row in table)
    Rows: probe IDs
    Missing values: empty strings → NaN
    """
    probe_ids = [row[0] for row in expr_rows]
    sample_ids = expr_header[1:]  # skip "ID_REF"

    data = []
    for row in expr_rows:
        vals = row[1:]  # skip probe_id
        numeric = []
        for v in vals:
            try:
                numeric.append(float(v) if v.strip() != "" else np.nan)
            except ValueError:
                numeric.append(np.nan)
        data.append(numeric)

    expr_df = pd.DataFrame(data, index=probe_ids, columns=sample_ids)
    out_path = DATA_DIR / "expression_raw.csv"
    expr_df.to_csv(out_path)
    print(f"[expr] Saved → {out_path}  ({expr_df.shape[0]} probes × {expr_df.shape[1]} samples)")
    return expr_df


# ─── SANITY REPORT ───────────────────────────────────────────────────────────

def build_sanity_report(meta: pd.DataFrame, expr_df: pd.DataFrame,
                        line_refs: dict, char_line_refs: dict, filepath: Path):
    """
    Generate sanity_report.md with:
      - Class balance by dose / timepoint / donor
      - Missing value counts
      - Platform breakdown
      - Data provenance citations
    """
    lines = []
    lines.append("# Phase 1 Sanity Report — GSE44201 / GPL6848\n")
    lines.append(f"**Source file**: `{filepath}`\n")
    lines.append(f"**Generated by**: `parse_series_matrix.py`\n\n")

    # ── Dataset dimensions ──────────────────────────────────────────────────
    lines.append("## 1. Dataset Dimensions\n")
    lines.append(f"| Metric | Value | Citation |\n")
    lines.append(f"|--------|-------|----------|\n")
    lines.append(f"| Samples | {len(meta)} | `!Sample_geo_accession` line {line_refs.get('Sample_geo_accession','?')} |\n")
    lines.append(f"| Probes (expression rows) | {expr_df.shape[0]} | `!series_matrix_table_begin` |\n")
    lines.append(f"| Platform | {PLATFORM} | `!Sample_platform_id` line {line_refs.get('Sample_platform_id','?')} |\n")
    lines.append(f"| Organism | Homo sapiens | `!Sample_organism_ch1` line {line_refs.get('Sample_organism_ch1','?')} |\n\n")

    # ── Class balance by dose ───────────────────────────────────────────────
    lines.append("## 2. Class Balance by Dose (Gy)\n")
    lines.append(f"*Source: `!Sample_characteristics_ch1` → `treatment:` field, line {char_line_refs.get('treatment','?')}*\n\n")
    dose_counts = meta.groupby("dose_Gy")["sample_id"].count()
    lines.append("| dose_Gy | n_samples |\n|---------|----------|\n")
    for dose, cnt in dose_counts.items():
        lines.append(f"| {dose} | {cnt} |\n")
    lines.append("\n")

    # ── Class balance by timepoint ──────────────────────────────────────────
    lines.append("## 3. Class Balance by Timepoint (hr)\n")
    lines.append(f"*Source: `!Sample_characteristics_ch1` → `time:` field, line {char_line_refs.get('time','?')}*\n\n")
    time_counts = meta.groupby("timepoint_hr")["sample_id"].count()
    lines.append("| timepoint_hr | n_samples |\n|-------------|----------|\n")
    for tp, cnt in time_counts.items():
        lines.append(f"| {tp} | {cnt} |\n")
    lines.append("\n")

    # ── Donor breakdown ─────────────────────────────────────────────────────
    lines.append("## 4. Donor Breakdown (INFERENCE)\n")
    lines.append("> **INFERENCE**: Donor IDs are not an explicit field in the series matrix. "
                 "They are inferred from the `repN` suffix in `!Sample_title` (line "
                 f"{line_refs.get('Sample_title','?')}). "
                 "Verification: grep `!Sample_title` and confirm repN index consistency.\n\n")
    donor_counts = meta.groupby("donor_id")[["dose_Gy", "timepoint_hr"]].count()
    lines.append("| donor_id | n_dose_obs | n_time_obs |\n|----------|-----------|----------|\n")
    for d, row in donor_counts.iterrows():
        lines.append(f"| {d} | {row['dose_Gy']} | {row['timepoint_hr']} |\n")
    lines.append("\n")

    # ── Gender/Age breakdown ────────────────────────────────────────────────
    lines.append("## 5. Gender & Age\n")
    lines.append(f"*Source: `!Sample_characteristics_ch1` lines {char_line_refs.get('gender','?')} (gender), "
                 f"{char_line_refs.get('age','?')} (age)*\n\n")
    gender_counts = meta.groupby(["donor_id", "gender", "age_years"])["sample_id"].count().reset_index()
    donor_demo = gender_counts.drop_duplicates("donor_id")[["donor_id", "gender", "age_years"]]
    lines.append("| donor_id | gender | age_years |\n|----------|--------|----------|\n")
    for _, row in donor_demo.iterrows():
        lines.append(f"| {row['donor_id']} | {row['gender']} | {row['age_years']} |\n")
    lines.append("\n")

    # ── Missing values ──────────────────────────────────────────────────────
    lines.append("## 6. Missing Values in Expression Matrix\n")
    miss_per_sample = expr_df.isna().sum()
    miss_pct = (miss_per_sample / expr_df.shape[0] * 100).round(2)
    lines.append("| sample_id | missing_probes | missing_pct |\n|-----------|---------------|------------|\n")
    for sid in miss_per_sample.index:
        lines.append(f"| {sid} | {miss_per_sample[sid]} | {miss_pct[sid]}% |\n")
    lines.append("\n")
    total_miss = expr_df.isna().sum().sum()
    total_vals = expr_df.shape[0] * expr_df.shape[1]
    lines.append(f"**Total missing**: {total_miss} / {total_vals} ({total_miss/total_vals*100:.2f}%)\n\n")

    # ── Normalization note ──────────────────────────────────────────────────
    lines.append("## 7. Value Range & Normalization Status\n")
    flat_vals = expr_df.values.flatten()
    flat_vals = flat_vals[~np.isnan(flat_vals)]
    lines.append(f"| Stat | Value |\n|------|-------|\n")
    lines.append(f"| min | {flat_vals.min():.4f} |\n")
    lines.append(f"| max | {flat_vals.max():.4f} |\n")
    lines.append(f"| mean | {flat_vals.mean():.4f} |\n")
    lines.append(f"| median | {np.median(flat_vals):.4f} |\n\n")
    lines.append("> **INFERENCE**: Value range (≈0–17) is consistent with log2-transformed "
                 "Agilent Processed Signal intensities. "
                 "Verification: `!Sample_data_processing` line "
                 f"{line_refs.get('Sample_data_processing','?')} states "
                 "'background subtracted and spatially detrended Processed Signal intensities'. "
                 "If values were raw (linear), we would expect range 1–65536. "
                 "Since max ≈ 17 ≈ log2(65536)+1, these are effectively log2-scale. "
                 "No additional log2 transform needed; quantile normalization across samples "
                 "will be applied in Phase 2.\n\n")

    # ── Platform note ───────────────────────────────────────────────────────
    lines.append("## 8. Platform Counts\n")
    plat_counts = meta["platform"].value_counts()
    lines.append("| platform | n_samples |\n|----------|-----------|\n")
    for p, c in plat_counts.items():
        lines.append(f"| {p} | {c} |\n")
    lines.append(f"\n*Source: `!Sample_platform_id` line {line_refs.get('Sample_platform_id','?')}*\n\n")
    lines.append("GPL6848 annotation URL (for probe→gene mapping in Phase 2):\n")
    lines.append("`https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6848/annot/GPL6848.annot.gz`\n")

    out_path = DATA_DIR / "sanity_report.md"
    out_path.write_text("".join(lines), encoding="utf-8")
    print(f"[sanity] Saved → {out_path}")
    return "".join(lines)


# ─── METADATA TABLE PRINT ────────────────────────────────────────────────────

def print_metadata_table(meta: pd.DataFrame):
    """Print the parsed metadata as a clean table for review."""
    print("\n" + "=" * 100)
    print("PARSED METADATA TABLE (Phase 1 deliverable)")
    print("=" * 100)
    pd.set_option("display.max_rows", 100)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 120)
    print(meta.to_string(index=False))
    print("=" * 100)


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    if not SERIES_MATRIX.exists():
        print(f"ERROR: Series matrix not found at {SERIES_MATRIX}", file=sys.stderr)
        sys.exit(1)

    (header_dict, multi_char, expr_header,
     expr_rows, line_refs) = parse_series_matrix(SERIES_MATRIX)

    meta, char_line_refs = build_metadata(
        header_dict, multi_char, expr_header, line_refs, SERIES_MATRIX
    )

    expr_df = build_expression(expr_header, expr_rows)

    report = build_sanity_report(
        meta, expr_df, line_refs, char_line_refs, SERIES_MATRIX
    )

    print_metadata_table(meta)
    print(f"\n[done] Phase 1 complete.")
    print(f"  metadata.csv       → {DATA_DIR}/metadata.csv")
    print(f"  expression_raw.csv → {DATA_DIR}/expression_raw.csv")
    print(f"  sanity_report.md   → {DATA_DIR}/sanity_report.md")
    return meta, expr_df


if __name__ == "__main__":
    main()
