"""
tests/test_phase4.py — Automated tests for Phase 4 Model Interpretation & Pathway Enrichment.
Run after: python3 phase4_interpret.py && python3 phase4_enrichment.py
"""
import sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIG = ROOT / "figures"

needs_results = lambda f: pytest.mark.skipif(
    not (RESULTS / f).exists(), reason=f"{f} not yet generated"
)

class TestSHAPInterpretation:

    @needs_results("shap_importance.csv")
    def test_shap_importance_file_exists(self):
        assert (RESULTS / "shap_importance.csv").exists()

    @needs_results("shap_importance.csv")
    def test_shap_importance_columns(self):
        df = pd.read_csv(RESULTS / "shap_importance.csv")
        assert "gene" in df.columns
        assert "mean_abs_shap" in df.columns

    @needs_results("shap_importance.csv")
    def test_shap_features_count(self):
        df = pd.read_csv(RESULTS / "shap_importance.csv")
        assert len(df) == 100, f"Expected 100 features from model, found {len(df)}"

    @needs_results("shap_importance.csv")
    def test_shap_values_positive(self):
        df = pd.read_csv(RESULTS / "shap_importance.csv")
        assert (df["mean_abs_shap"] >= 0).all(), "Mean absolute SHAP values must be >= 0"

    def test_shap_figures_exist(self):
        assert (FIG / "shap_bar.png").exists()
        assert (FIG / "shap_summary.png").exists()

class TestPathwayEnrichment:

    @needs_results("pathway_enrichment.csv")
    def test_enrichment_file_exists(self):
        assert (RESULTS / "pathway_enrichment.csv").exists()

    @needs_results("pathway_enrichment.csv")
    def test_enrichment_columns(self):
        df = pd.read_csv(RESULTS / "pathway_enrichment.csv")
        required = ["Gene_set", "Term", "Overlap", "P-value", "Adjusted P-value", "Genes"]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    @needs_results("pathway_enrichment.csv")
    def test_enrichment_significance(self):
        df = pd.read_csv(RESULTS / "pathway_enrichment.csv")
        assert (df["Adjusted P-value"] < 0.05).all(), "Unfiltered insignificant pathways found"

    def test_enrichment_figure_exists(self):
        assert (FIG / "enrichment_barplot.png").exists()
