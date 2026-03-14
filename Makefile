# Radiation ML Pipeline ─ Makefile
# =====================================
# Usage:
#   make phase1   — parse series matrix
#   make phase2   — full preprocessing + DE + visualizations
#   make phase3   — ML training
#   make all      — run all phases end-to-end
#   make test     — run all pytest tests
#   make clean    — remove generated outputs

PYTHON := python3
DATA   := data
FIG    := figures
RES    := results

.PHONY: all phase1 phase2 phase3 phase4 test clean

all: phase1 phase2 phase3 phase4 test
	@echo "✓ All phases complete."

phase1:
	@echo "── Phase 1: Parse series matrix ──"
	$(PYTHON) parse_series_matrix.py

phase2: phase1
	@echo "── Phase 2a: Preprocessing ──"
	$(PYTHON) phase2_preprocess.py
	@echo "── Phase 2b: Differential Expression ──"
	$(PYTHON) phase2_de.py
	@echo "── Phase 2c: Visualizations ──"
	$(PYTHON) phase2_visualizations.py

phase3: phase2
	@echo "── Phase 3: ML Training (Permutation test takes ~10m) ──"
	$(PYTHON) phase3_train.py

phase4: phase3
	@echo "── Phase 4a: Model Interpretation (SHAP) ──"
	$(PYTHON) phase4_interpret.py
	@echo "── Phase 4b: Pathway Enrichment (GSEApy) ──"
	$(PYTHON) phase4_enrichment.py

test:
	@echo "── Running all tests ──"
	$(PYTHON) -m pytest tests/ -v --tb=short

clean:
	rm -rf $(DATA)/expression_normalized.csv \
	       $(DATA)/expression_gene_level.csv \
	       $(DATA)/expression_top5000.csv \
	       $(DATA)/de_results.csv \
	       $(DATA)/top20_genes.csv \
	       $(DATA)/top50_genes.csv \
	       $(DATA)/GPL6848.annot.gz \
	       $(DATA)/GPL6848_family.soft.gz \
	       $(FIG)/*.png $(FIG)/*.html \
	       $(RES)/*.csv $(RES)/*.pkl $(RES)/*.png
	@echo "Cleaned generated outputs."
