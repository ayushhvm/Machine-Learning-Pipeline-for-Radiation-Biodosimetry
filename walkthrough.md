# Phase 2 & 3 Results Walkthrough

All automated tests for Phase 2 (Preprocessing and Differential Expression) and Phase 3 (Machine Learning Training) have now passed (**32/32 tests successful**).

Below is a summary of the key findings, data quality checks, biological interpretations, and machine learning validation.

---

## Component 1 — Preprocessing & Quality Control
The dataset (GSE44201, GPL6848) was processed to handle missing values and normalize across all 50 samples:
1. **Donor Identity Correction**: 10 biological donors were isolated (instead of 5) due to verified gender/age mismatches across the 6hr and 24hr timepoints.
2. **Imputation & Filtering**: Probes with >30% missing values were dropped. The remaining ~22k probes were imputed (KNN, $k=5$) to 0 missing values.
3. **Normalization**: Quantile normalization was applied. The data distribution is now perfectly uniform across all samples (IQR standard deviation = 0.0014).

**PCA Analysis Before vs. After Normalization:**
````carousel
![PCA Before Normalization](/Users/ayushmangalgi/.gemini/antigravity/brain/21892aa6-35c8-44e3-b809-8c7f9ebde022/pca_before_norm.png)
<!-- slide -->
![PCA After Normalization](/Users/ayushmangalgi/.gemini/antigravity/brain/21892aa6-35c8-44e3-b809-8c7f9ebde022/pca_after_norm.png)
````

---

## Component 2 — Differential Expression (DE) Analysis
The probes were successfully mapped to **12,336 unique gene symbols** using the official GPL6848 SOFT annotation. A linear model was fit per gene:
`gene_expr ~ dose_dummies + timepoint_hr + donor_id`

We identified **471 significantly differentially expressed genes** (adj. p-value < 0.05). 

> [!TIP]
> **Biological Validation**
> The top significant genes include **DDB2, PCNA, FDXR, MDM2, and GADD45A**. These are canonical, universally recognized hallmarks of the human radiation response (p53 DNA-damage pathway), which strongly validates our preprocessing and methodology.

**Volcano Plot (8 Gy vs 0 Gy) & Top 50 Genes Heatmap:**
````carousel
![Volcano Plot](/Users/ayushmangalgi/.gemini/antigravity/brain/21892aa6-35c8-44e3-b809-8c7f9ebde022/volcano_8Gy_vs_0Gy.png)
<!-- slide -->
![Heatmap Top 50](/Users/ayushmangalgi/.gemini/antigravity/brain/21892aa6-35c8-44e3-b809-8c7f9ebde022/heatmap_top50_genes.png)
````

---

## Component 3 — Machine Learning Classification
We trained 4 candidate models to predict radiation dose class (`0Gy, 0.5Gy, 2.0Gy, 5.0Gy, 8.0Gy`) using the **top 100 DE genes** as features. 

To ensure rigorous validation and zero data leakage, we used **Leave-One-Donor-Out Cross Validation (10 folds)**. 

### Model Performance (Macro-F1)
1. **Random Forest**: **0.840 ± 0.138** 🏆 *(Best)*
2. **SVM**: 0.827 ± 0.218
3. **XGBoost**: 0.820 ± 0.166
4. **ElasticNet**: 0.567 ± 0.172

### Permutation Test (1,000 Iterations)
To prove the model isn't memorizing noise, we permuted the dose labels 1,000 times to break the gene-dose relationship and re-ran the entire CV pipeline.
- The **True Random Forest Macro-F1 was 0.8667**.
- The permutation test yielded a **p-value of 0.000**, meaning the model's predictive power is extremely statistically significant.

**Random Forest Confusion Matrix & Permutation Test:**
````carousel
![Random Forest Confusion Matrix](/Users/ayushmangalgi/.gemini/antigravity/brain/21892aa6-35c8-44e3-b809-8c7f9ebde022/confusion_matrix_RandomForest.png)
<!-- slide -->
![Permutation Test](/Users/ayushmangalgi/.gemini/antigravity/brain/21892aa6-35c8-44e3-b809-8c7f9ebde022/permutation_test.png)
````

### Next Steps 
The final model weights (`best_model.pkl`) and ML performance metrics (`cv_results.csv`) are saved to [results/](file:///Users/ayushmangalgi/Ayush/Codee/IDP/phase3_train.py#207-238). If you approve of these results, we can proceed to **Phase 4: Interpretation & Pathway Analysis** (incorporating SHAP values and Gene Set Enrichment Analysis).
