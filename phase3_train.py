#!/usr/bin/env python3
"""
Phase 3 — ML Training: Radiation Dose Classification
======================================================
Target   : dose_Gy (5 classes: 0.0, 0.5, 2.0, 5.0, 8.0)
Features : top 100 genes by DE adj_pvalue (from top50_genes.csv + de_results.csv)
           Falls back to top-100 by variance if < 20 significant DE genes.

Validation: Leave-One-Donor-Out CV (10 folds — 10 unique donor groups confirmed
            from metadata.csv)

Models:
  1. Random Forest (sklearn)
  2. XGBoost
  3. Elastic Net (LogisticRegression, saga solver)
  4. SVM (RBF kernel)

Metrics per fold: accuracy, macro-F1, balanced accuracy, confusion matrix.
Permutation test (1000 iter) on best macro-F1 model.

Outputs:
  results/cv_results.csv
  results/permutation_results.csv
  results/confusion_matrix_<model>.png
  results/best_model.pkl

All paths cited; no facts invented.
"""

import sys, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                             balanced_accuracy_score, confusion_matrix)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from tqdm import tqdm
import random

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT    = Path(__file__).parent
DATA    = ROOT / "data"
RESULTS = ROOT / "results"
FIG     = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


# ─── FEATURE SELECTION ───────────────────────────────────────────────────────

def select_features(top_n: int = 100) -> list:
    """
    Select top_n genes for modeling.
    Priority: DE adj_pvalue → variance.
    """
    de_path = DATA / "de_results.csv"
    top5000_path = DATA / "expression_top5000.csv"

    print(f"  Selecting top {top_n} feature genes …")

    if de_path.exists():
        de = pd.read_csv(de_path)
        best_per_gene = (de.sort_values("adj_pvalue")
                           .groupby("gene")
                           .first()
                           .reset_index()
                           .sort_values("adj_pvalue"))
        n_sig = (best_per_gene["adj_pvalue"] < 0.05).sum()
        print(f"  Significant DE genes (adj_p < 0.05): {n_sig}")

        if n_sig >= 20:
            genes = best_per_gene["gene"].head(top_n).tolist()
            print(f"  Source: DE adj_pvalue ranking")
        else:
            # Fallback: variance
            print(f"  INFERENCE: < 20 sig DE genes → using top-{top_n} by variance")
            expr_top = pd.read_csv(top5000_path, index_col=0)
            genes = expr_top.var(axis=1).nlargest(top_n).index.tolist()
    else:
        print("  INFERENCE: de_results.csv not found → using variance ranking")
        expr_top = pd.read_csv(top5000_path, index_col=0)
        genes = expr_top.var(axis=1).nlargest(top_n).index.tolist()

    print(f"  Feature genes selected: {len(genes)}")
    return genes


# ─── DATA LOADING ────────────────────────────────────────────────────────────

def load_ml_data(genes: list):
    meta = pd.read_csv(DATA / "metadata.csv")
    expr = pd.read_csv(DATA / "expression_top5000.csv", index_col=0)

    # Keep selected genes
    genes_avail = [g for g in genes if g in expr.index]
    if len(genes_avail) < len(genes):
        print(f"  ⚠ {len(genes) - len(genes_avail)} feature genes not in expression matrix")
    genes = genes_avail

    expr = expr.loc[genes]                              # genes × samples
    common = [c for c in expr.columns if c in meta["sample_id"].values]
    expr = expr[common]
    meta = meta[meta["sample_id"].isin(common)].copy()
    meta = meta.set_index("sample_id").loc[common].reset_index()

    X = expr.T.values  # samples × genes
    y = meta["dose_Gy"].values
    donors = meta["donor_id"].values

    print(f"  X shape: {X.shape}    unique doses: {sorted(np.unique(y))}")
    print(f"  Donors: {sorted(np.unique(donors))}")
    return X, y, donors, meta, genes


# ─── MODELS ──────────────────────────────────────────────────────────────────

def get_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            n_jobs=-1, random_state=RANDOM_SEED, class_weight="balanced"
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            use_label_encoder=False, eval_metric="mlogloss",
            random_state=RANDOM_SEED, n_jobs=-1,
            verbosity=0,
        ),
        "ElasticNet": LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.5,
            C=0.1, max_iter=2000, random_state=RANDOM_SEED,
            class_weight="balanced",
        ),
        "SVM": SVC(
            kernel="rbf", C=1.0, probability=True,
            random_state=RANDOM_SEED, class_weight="balanced",
        ),
    }


# ─── LEAVE-ONE-DONOR-OUT CV ──────────────────────────────────────────────────

def run_loocv(X, y, donors, models: dict) -> pd.DataFrame:
    """
    10-fold Leave-One-Donor-Out CV.
    Within each fold: StandardScaler fit on train, applied to test.
    """
    unique_donors = sorted(np.unique(donors))
    print(f"\n  LOO-CV: {len(unique_donors)} folds (one per donor group)")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    class_names = le.classes_

    fold_results = []

    for donor in tqdm(unique_donors, desc="  LOO folds"):
        test_mask  = donors == donor
        train_mask = ~test_mask

        X_train, X_test   = X[train_mask], X[test_mask]
        y_train, y_test   = y_enc[train_mask], y_enc[test_mask]

        # Scale inside fold (no leakage)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        for name, model in models.items():
            clf = type(model)(**model.get_params())   # fresh instance per fold
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)

            fold_results.append({
                "donor_held_out": donor,
                "model": name,
                "n_test": int(test_mask.sum()),
                "accuracy": accuracy_score(y_test, y_pred),
                "macro_f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
                "balanced_acc": balanced_accuracy_score(y_test, y_pred),
                "y_true": y_test.tolist(),
                "y_pred": y_pred.tolist(),
                "classes": class_names.tolist(),
            })

    cv_df = pd.DataFrame(fold_results)
    return cv_df, class_names


# ─── AGGREGATE & PRINT RESULTS ───────────────────────────────────────────────

def summarize_results(cv_df: pd.DataFrame) -> str:
    print("\n" + "=" * 60)
    print("CV RESULTS SUMMARY (Leave-One-Donor-Out)")
    print("=" * 60)

    summary = (cv_df.groupby("model")
                    .agg(
                        mean_acc =("accuracy",    "mean"),
                        std_acc  =("accuracy",    "std"),
                        mean_f1  =("macro_f1",    "mean"),
                        std_f1   =("macro_f1",    "std"),
                        mean_bal =("balanced_acc","mean"),
                        std_bal  =("balanced_acc","std"),
                    )
                    .reset_index()
                    .sort_values("mean_f1", ascending=False))

    for _, row in summary.iterrows():
        print(f"  {row['model']:14s} | "
              f"Acc={row['mean_acc']:.3f}±{row['std_acc']:.3f} | "
              f"MacroF1={row['mean_f1']:.3f}±{row['std_f1']:.3f} | "
              f"BalAcc={row['mean_bal']:.3f}±{row['std_bal']:.3f}")

    # Save full per-fold results (without list columns)
    save_df = cv_df.drop(columns=["y_true", "y_pred", "classes"])
    save_df.to_csv(RESULTS / "cv_results.csv", index=False)
    print(f"\n  Saved → results/cv_results.csv")

    best_model = summary.iloc[0]["model"]
    print(f"  Best model by macro-F1: {best_model}")
    return best_model


# ─── CONFUSION MATRIX ────────────────────────────────────────────────────────

def plot_confusion_matrices(cv_df: pd.DataFrame, class_names):
    for model_name in cv_df["model"].unique():
        sub = cv_df[cv_df["model"] == model_name]
        all_true = []
        all_pred = []
        for _, row in sub.iterrows():
            all_true.extend(row["y_true"])
            all_pred.extend(row["y_pred"])

        cm = confusion_matrix(all_true, all_pred)
        labels = [f"{c} Gy" for c in class_names]

        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor("#1e1e2e")
        ax.set_facecolor("#1e1e2e")

        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels,
                    ax=ax, cbar_kws={"shrink": 0.7},
                    linewidths=0.5, linecolor="#444")

        ax.set_xlabel("Predicted Dose", color="white", fontsize=11)
        ax.set_ylabel("True Dose", color="white", fontsize=11)
        ax.set_title(f"Confusion Matrix — {model_name}\n(aggregated LOO-CV)",
                     color="white", fontsize=11, fontweight="bold")
        ax.tick_params(colors="white", labelsize=9)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        plt.setp(ax.get_yticklabels(), rotation=0)
        plt.tight_layout()

        fname = FIG / f"confusion_matrix_{model_name}.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        print(f"  Saved {fname.name}")


# ─── PERMUTATION TEST ─────────────────────────────────────────────────────────

def permutation_test(X, y, donors, best_model_name: str,
                     n_permutations: int = 1000) -> dict:
    """
    Permute y labels 1000 times; rerun LOO-CV with best model.
    p-value = fraction of permuted macro-F1 ≥ observed macro-F1.
    """
    print(f"\n  Permutation test ({n_permutations} iters) for {best_model_name} …")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    unique_donors = sorted(np.unique(donors))
    models = get_models()
    clf_template = models[best_model_name]

    def _quick_loocv(y_perm):
        f1s = []
        for donor in unique_donors:
            test_mask  = donors == donor
            train_mask = ~test_mask
            X_tr = StandardScaler().fit_transform(X[train_mask])
            X_te = StandardScaler().fit_transform(X[test_mask])
            clf = type(clf_template)(**clf_template.get_params())
            clf.fit(X_tr, y_perm[train_mask])
            pred = clf.predict(X_te)
            f1s.append(f1_score(y_perm[test_mask], pred,
                                average="macro", zero_division=0))
        return np.mean(f1s)

    # Observed score
    obs_f1 = _quick_loocv(y_enc)
    print(f"    Observed macro-F1: {obs_f1:.4f}")

    def _one_permutation(seed):
        rng = np.random.RandomState(seed)
        y_perm = y_enc.copy()
        rng.shuffle(y_perm)
        return _quick_loocv(y_perm)

    from joblib import Parallel, delayed
    perm_f1s = Parallel(n_jobs=-1, verbose=5)(
        delayed(_one_permutation)(i) for i in range(n_permutations)
    )

    pval = np.mean(np.array(perm_f1s) >= obs_f1)
    print(f"    Permutation p-value: {pval:.4f}  (criterion < 0.05)")

    perm_df = pd.DataFrame({
        "model": best_model_name,
        "observed_f1": obs_f1,
        "perm_mean_f1": np.mean(perm_f1s),
        "perm_std_f1": np.std(perm_f1s),
        "p_value": pval,
        "n_permutations": n_permutations,
    }, index=[0])
    perm_df.to_csv(RESULTS / "permutation_results.csv", index=False)
    print(f"    Saved → results/permutation_results.csv")

    # Histogram
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")
    ax.hist(perm_f1s, bins=40, color="#3498db", alpha=0.7, edgecolor="#1e1e2e")
    ax.axvline(obs_f1, color="#e74c3c", lw=2, label=f"Observed F1={obs_f1:.3f}")
    ax.set_xlabel("Macro-F1 (permuted)", color="white", fontsize=11)
    ax.set_ylabel("Count", color="white", fontsize=11)
    ax.set_title(f"Permutation Test — {best_model_name}\np={pval:.4f}",
                 color="white", fontsize=12)
    ax.tick_params(colors="white")
    for sp in ax.spines.values(): sp.set_edgecolor("#444")
    ax.legend(fontsize=9, facecolor="#333", labelcolor="white")
    plt.tight_layout()
    plt.savefig(FIG / "permutation_test.png", dpi=150, bbox_inches="tight",
                facecolor="#1e1e2e")
    plt.close()
    print(f"    Saved permutation_test.png")
    return {"observed_f1": obs_f1, "p_value": pval}


# ─── TRAIN FINAL MODEL & SAVE ─────────────────────────────────────────────────

def train_and_save_best(X, y, donors, best_model_name: str, genes: list):
    """Train best model on all 50 samples, save as pkl."""
    print(f"\n  Training final {best_model_name} on all samples …")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    models = get_models()
    clf = type(models[best_model_name])(**models[best_model_name].get_params())
    clf.fit(X_scaled, y_enc)

    bundle = {
        "model": clf,
        "scaler": scaler,
        "label_encoder": le,
        "feature_genes": genes,
        "train_shape": X.shape,
        "dose_classes": le.classes_.tolist(),
        "notes": (
            "Trained on GSE44201/GPL6848. "
            "Input: log2-quantile-normalized Agilent probe intensities, "
            "median-aggregated to gene level. "
            "Features: top-100 genes by DE adj_pvalue vs 0Gy. "
            "Validation: 10-fold Leave-One-Donor-Out CV. "
        ),
    }
    out = RESULTS / "best_model.pkl"
    with open(out, "wb") as f:
        pickle.dump(bundle, f, protocol=4)
    print(f"  Saved → {out}")
    return bundle


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("PHASE 3 — ML TRAINING (Leave-One-Donor-Out CV)")
    print("=" * 60)

    genes  = select_features(top_n=100)
    X, y, donors, meta, genes = load_ml_data(genes)
    models = get_models()

    cv_df, class_names = run_loocv(X, y, donors, models)
    best_model_name = summarize_results(cv_df)
    plot_confusion_matrices(cv_df, class_names)
    perm = permutation_test(X, y, donors, best_model_name, n_permutations=1000)
    bundle = train_and_save_best(X, y, donors, best_model_name, genes)

    print("\n" + "=" * 60)
    print("PHASE 3 COMPLETE")
    print("=" * 60)
    print(f"  Best model    : {best_model_name}")
    print(f"  Observed F1   : {perm['observed_f1']:.4f}")
    print(f"  Permutation p : {perm['p_value']:.4f}")
    print(f"  Saved         : results/best_model.pkl, results/cv_results.csv")


if __name__ == "__main__":
    main()
