"""
tests/test_phase2.py — Automated tests for Phase 2 preprocessing and DE outputs.
Run after: python3 phase2_preprocess.py && python3 phase2_de.py
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

needs_data = lambda f: pytest.mark.skipif(
    not (DATA / f).exists(), reason=f"{f} not yet generated"
)


class TestPreprocessing:

    @pytest.mark.skipif(not (DATA / "metadata.csv").exists(), reason="metadata.csv missing")
    def test_donor_ids_are_ten(self):
        """Confirmed: 10 unique donors — not 5 — due to gender mismatch across timepoints."""
        meta = pd.read_csv(DATA / "metadata.csv")
        n = meta["donor_id"].nunique()
        assert n == 10, f"Expected 10 unique donors, got {n}"

    @pytest.mark.skipif(not (DATA / "metadata.csv").exists(), reason="metadata.csv missing")
    def test_donor_id_format(self):
        """donor_id must be in format '6hr_Donor_N' or '24hr_Donor_N'."""
        meta = pd.read_csv(DATA / "metadata.csv")
        import re
        pattern = re.compile(r"^(6|24)hr_Donor_\d+$")
        bad = [d for d in meta["donor_id"].unique() if not pattern.match(str(d))]
        assert bad == [], f"Malformed donor IDs: {bad}"

    @pytest.mark.skipif(not (DATA / "expression_normalized.csv").exists(),
                        reason="expression_normalized.csv missing")
    def test_no_nans_after_normalization(self):
        expr = pd.read_csv(DATA / "expression_normalized.csv", index_col=0)
        n_nan = expr.isna().sum().sum()
        assert n_nan == 0, f"NaNs remain in normalized expression: {n_nan}"

    @pytest.mark.skipif(not (DATA / "expression_normalized.csv").exists(),
                        reason="expression_normalized.csv missing")
    def test_normalized_has_50_samples(self):
        expr = pd.read_csv(DATA / "expression_normalized.csv", index_col=0, nrows=1)
        assert expr.shape[1] == 50, f"Expected 50 samples, got {expr.shape[1]}"

    @pytest.mark.skipif(not (DATA / "expression_normalized.csv").exists(),
                        reason="expression_normalized.csv missing")
    def test_probe_filtering_reduced_probes(self):
        """After filtering, fewer than 41015 probes remain."""
        expr = pd.read_csv(DATA / "expression_normalized.csv", index_col=0)
        assert expr.shape[0] < 41015, \
            f"Probe filtering had no effect: {expr.shape[0]} probes remain"

    @pytest.mark.skipif(not (DATA / "expression_gene_level.csv").exists(),
                        reason="expression_gene_level.csv missing")
    def test_gene_level_has_fewer_rows_than_probes(self):
        expr_probe = pd.read_csv(DATA / "expression_normalized.csv", index_col=0)
        expr_gene = pd.read_csv(DATA / "expression_gene_level.csv", index_col=0)
        assert expr_gene.shape[0] < expr_probe.shape[0], \
            "Gene-level should have fewer rows than probe-level"

    @pytest.mark.skipif(not (DATA / "expression_gene_level.csv").exists(),
                        reason="expression_gene_level.csv missing")
    def test_gene_level_no_nans(self):
        expr_gene = pd.read_csv(DATA / "expression_gene_level.csv", index_col=0)
        assert expr_gene.isna().sum().sum() == 0, "NaNs in gene-level expression"

    @pytest.mark.skipif(not (DATA / "expression_top5000.csv").exists(),
                        reason="expression_top5000.csv missing")
    def test_top5000_exactly_5000_or_fewer(self):
        expr = pd.read_csv(DATA / "expression_top5000.csv", index_col=0)
        assert expr.shape[0] <= 5000, f"top5000 has {expr.shape[0]} rows (> 5000?)"
        assert expr.shape[0] > 100, f"top5000 has only {expr.shape[0]} genes"


class TestDifferentialExpression:

    @pytest.mark.skipif(not (DATA / "de_results.csv").exists(),
                        reason="de_results.csv missing")
    def test_de_required_columns(self):
        de = pd.read_csv(DATA / "de_results.csv")
        for col in ["gene", "contrast", "logFC", "t_stat", "pvalue", "adj_pvalue"]:
            assert col in de.columns, f"Missing column: {col}"

    @pytest.mark.skipif(not (DATA / "de_results.csv").exists(),
                        reason="de_results.csv missing")
    def test_de_has_four_contrasts(self):
        de = pd.read_csv(DATA / "de_results.csv")
        contrasts = de["contrast"].unique()
        assert len(contrasts) == 4, f"Expected 4 contrasts, got {contrasts}"

    @pytest.mark.skipif(not (DATA / "de_results.csv").exists(),
                        reason="de_results.csv missing")
    def test_pvalues_in_range(self):
        de = pd.read_csv(DATA / "de_results.csv")
        assert (de["pvalue"] >= 0).all() and (de["pvalue"] <= 1).all()
        assert (de["adj_pvalue"] >= 0).all() and (de["adj_pvalue"] <= 1).all()

    @pytest.mark.skipif(not (DATA / "top20_genes.csv").exists(),
                        reason="top20_genes.csv missing")
    def test_top20_has_20_rows(self):
        top20 = pd.read_csv(DATA / "top20_genes.csv")
        assert len(top20) == 20, f"top20_genes.csv has {len(top20)} rows"

    @pytest.mark.skipif(not (DATA / "top50_genes.csv").exists(),
                        reason="top50_genes.csv missing")
    def test_top50_has_50_rows(self):
        top50 = pd.read_csv(DATA / "top50_genes.csv")
        assert len(top50) == 50, f"top50_genes.csv has {len(top50)} rows"


class TestPhase3:

    @pytest.mark.skipif(not (RESULTS / "cv_results.csv").exists(),
                        reason="cv_results.csv missing")
    def test_cv_has_ten_folds(self):
        cv = pd.read_csv(RESULTS / "cv_results.csv")
        for model in cv["model"].unique():
            sub = cv[cv["model"] == model]
            assert len(sub) == 10, f"Model {model} has {len(sub)} folds (expected 10)"

    @pytest.mark.skipif(not (RESULTS / "cv_results.csv").exists(),
                        reason="cv_results.csv missing")
    def test_macro_f1_numeric_in_range(self):
        cv = pd.read_csv(RESULTS / "cv_results.csv")
        assert cv["macro_f1"].between(0, 1).all(), "macro_f1 out of [0,1]"

    @pytest.mark.skipif(not (RESULTS / "best_model.pkl").exists(),
                        reason="best_model.pkl missing")
    def test_best_model_loadable(self):
        with open(RESULTS / "best_model.pkl", "rb") as f:
            bundle = pickle.load(f)
        assert "model" in bundle
        assert "scaler" in bundle
        assert "feature_genes" in bundle
        assert len(bundle["feature_genes"]) > 0

    @pytest.mark.skipif(not (RESULTS / "permutation_results.csv").exists(),
                        reason="permutation_results.csv missing")
    def test_permutation_results_columns(self):
        perm = pd.read_csv(RESULTS / "permutation_results.csv")
        for col in ["model", "observed_f1", "p_value", "n_permutations"]:
            assert col in perm.columns, f"Missing column in permutation_results: {col}"
