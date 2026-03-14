# Radiation ML Explorer (Streamlit GUI)

This directory contains the Phase 5 Streamlit application that visualizes the end-to-end Radiation ML Pipeline.

## Features
- **Dark Theme**: Customized via `.streamlit/config.toml` to match the Matplotlib/Plotly figures generated in earlier phases.
- **Interactive Tabs**:
  1. **Overview & Data**: Dataset characteristics and Pre/Post normalization PCA.
  2. **Differential Expression**: Volcano plots, top 50 gene heatmaps, and an interactively filterable CSV table for the 471 significant DE genes.
  3. **ML Models**: Model leaderboard, Random Forest confusion matrix, and the 1000-iteration permutation test.
  4. **Interpretation & Pathways**: SHAP feature importance, beeswarm plots, and GSEApy pathway enrichment results showing the underlying radiation biological signals.

## Running the App

1. Ensure all previous phases have been run successfully (data populated in `data/`, `figures/`, `results/`).
2. Run the Streamlit server:
   ```bash
   streamlit run streamlit_app.py
   ```
3. Open the provided `localhost` URL in your browser.
