"""
tests/test_parse_series_matrix.py
Unit tests for Phase 1 — Series Matrix Parser
"""
import sys
import os
from pathlib import Path
import pandas as pd
import pytest

# ── Add parent to path ──────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
DATA_DIR = ROOT / "data"
SERIES_MATRIX = ROOT / "GSE44201 GPL6848 Series Matrix.txt"


# ─── Skip if source file missing (so CI can skip gracefully) ───────────────
needs_file = pytest.mark.skipif(
    not SERIES_MATRIX.exists(),
    reason=f"Series matrix not found at {SERIES_MATRIX}"
)
needs_data = pytest.mark.skipif(
    not (DATA_DIR / "metadata.csv").exists(),
    reason="metadata.csv not yet generated — run parse_series_matrix.py first"
)


# ─── Unit tests ─────────────────────────────────────────────────────────────

class TestMetadataCSV:
    """Tests run on the already-generated metadata.csv."""

    @needs_data
    def test_metadata_file_exists(self):
        assert (DATA_DIR / "metadata.csv").exists(), "metadata.csv missing"

    @needs_data
    def test_metadata_required_columns(self):
        meta = pd.read_csv(DATA_DIR / "metadata.csv")
        required = ["sample_id", "donor_id", "dose_Gy", "timepoint_hr", "platform"]
        for col in required:
            assert col in meta.columns, f"Column '{col}' missing from metadata.csv"

    @needs_data
    def test_known_sample_ids_exist(self):
        """
        CITE: sample IDs from line 30 of series matrix
        (!Sample_geo_accession). First 5 samples of the file.
        """
        known_ids = [
            "GSM1080589", "GSM1080590", "GSM1080591", "GSM1080592", "GSM1080593"
        ]
        meta = pd.read_csv(DATA_DIR / "metadata.csv")
        for sid in known_ids:
            assert sid in meta["sample_id"].values, f"Sample {sid} not found in metadata.csv"

    @needs_data
    def test_dose_values_are_valid(self):
        """Doses must be in {0, 0.5, 2, 5, 8} as per line 42 of series matrix."""
        valid_doses = {0.0, 0.5, 2.0, 5.0, 8.0}
        meta = pd.read_csv(DATA_DIR / "metadata.csv")
        actual = set(meta["dose_Gy"].dropna().unique())
        assert actual == valid_doses, f"Unexpected dose values: {actual}"

    @needs_data
    def test_timepoints_are_valid(self):
        """Timepoints must be {6, 24} as per line 41 of series matrix."""
        meta = pd.read_csv(DATA_DIR / "metadata.csv")
        actual = set(meta["timepoint_hr"].dropna().unique())
        assert actual == {6, 24}, f"Unexpected timepoints: {actual}"

    @needs_data
    def test_donor_id_not_null(self):
        """All donor_ids should be parsed (inferred from rep# in title)."""
        meta = pd.read_csv(DATA_DIR / "metadata.csv")
        null_donors = meta["donor_id"].isna().sum()
        assert null_donors == 0, f"{null_donors} samples have null donor_id"

    @needs_data
    def test_platform_is_gpl6848(self):
        """All samples must be from GPL6848 — line 53 of series matrix."""
        meta = pd.read_csv(DATA_DIR / "metadata.csv")
        assert (meta["platform"] == "GPL6848").all(), "Non-GPL6848 platforms found"

    @needs_data
    def test_ten_donors(self):
        """INFERENCE: 10 unique donors identified due to gender mismatches across timepoints."""
        meta = pd.read_csv(DATA_DIR / "metadata.csv")
        n_donors = meta["donor_id"].nunique()
        assert n_donors == 10, f"Expected 10 donors, found {n_donors}"

    @needs_data
    def test_sample_count(self):
        """50 samples expected (5 doses × 5 reps × 2 timepoints = 50)."""
        meta = pd.read_csv(DATA_DIR / "metadata.csv")
        assert len(meta) == 50, f"Expected 50 samples, found {len(meta)}"


class TestExpressionCSV:
    """Tests run on the already-generated expression_raw.csv."""

    @needs_data
    def test_expression_file_exists(self):
        assert (DATA_DIR / "expression_raw.csv").exists(), "expression_raw.csv missing"

    @needs_data
    def test_expression_dimensions(self):
        """Expression matrix: ~41015 probes × 50 samples (line 64 of series matrix)."""
        # Only check columns since reading 41k rows is slow in test; use nrows
        expr = pd.read_csv(DATA_DIR / "expression_raw.csv", index_col=0, nrows=5)
        assert expr.shape[1] == 50, f"Expected 50 sample columns, got {expr.shape[1]}"

    @needs_data
    def test_expression_columns_match_sample_ids(self):
        """Expression column names must equal sample_ids in metadata.csv."""
        meta = pd.read_csv(DATA_DIR / "metadata.csv")
        expr = pd.read_csv(DATA_DIR / "expression_raw.csv", index_col=0, nrows=1)
        meta_ids = set(meta["sample_id"].tolist())
        expr_ids = set(expr.columns.tolist())
        assert meta_ids == expr_ids, f"Sample ID mismatch between metadata and expression"

    @needs_data
    def test_expression_dtype_numeric(self):
        """Expression values must be floating point (not strings)."""
        expr = pd.read_csv(DATA_DIR / "expression_raw.csv", index_col=0, nrows=20)
        for col in expr.columns:
            assert expr[col].dtype in [float, "float64", "float32"], \
                f"Column {col} is not numeric"


class TestSeriesMatrixParser:
    """Direct parser tests (run against the raw file)."""

    @needs_file
    def test_parse_runs_without_error(self):
        from parse_series_matrix import parse_series_matrix
        header, multi_char, expr_header, expr_rows, line_refs = \
            parse_series_matrix(SERIES_MATRIX)
        assert len(header) > 0
        assert len(multi_char) > 0
        assert expr_header is not None
        assert len(expr_rows) > 100  # at minimum hundreds of probes

    @needs_file
    def test_platform_field_parsed(self):
        from parse_series_matrix import parse_series_matrix
        header, *_ = parse_series_matrix(SERIES_MATRIX)
        assert "Sample_platform_id" in header
        platforms = header["Sample_platform_id"]
        assert all(p == "GPL6848" for p in platforms if p), \
            "Non-GPL6848 platform found in header"
