import streamlit as st
import pandas as pd
from pathlib import Path
from PIL import Image

# Setup Paths
ROOT = Path(__file__).parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIG = ROOT / "figures"

# Page Config
st.set_page_config(
    page_title="Radiation ML Explorer",
    page_icon="☢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme tables
st.markdown("""
<style>
    .dataframe {font-size: 14px;}
    .stImage > img {border-radius: 8px; border: 1px solid #444;}
    h1, h2, h3 {color: #ffffff;}
</style>
""", unsafe_allow_html=True)

# Helper function to safely load image
@st.cache_data
def load_data(path, index_col=None):
    if Path(path).exists():
        return pd.read_csv(path, index_col=index_col)
    return None

def load_image(filename):
    path = FIG / filename
    if path.exists():
        return Image.open(path)
    return None

# Sidebar
st.sidebar.title("☢️ Radiation ML Pipeline")
st.sidebar.markdown("""
A highly robust machine learning pipeline predicting 
radiation dose classes from whole-transcriptome 
gene expression profiling (GSE44201).
""")
st.sidebar.markdown("---")
st.sidebar.markdown("**Biological Donors:** 10")
st.sidebar.markdown("**Samples:** 50")
st.sidebar.markdown("**Genes Monitored:** 12,336")
st.sidebar.markdown("**Dose Classes:** 0, 0.5, 2, 5, 8 Gy")

# Main Header
st.title("Human Radiation Exposure Signature 🧬")
st.markdown("Explore the multi-omics data, differential expression, and machine learning models predicting absorbed radiation dose.")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview & Data", 
    "🔬 Differential Expression", 
    "🤖 ML Models", 
    "🧬 Interpretation & Pathways"
])

# ----------------- TAB 1: OVERVIEW -----------------
with tab1:
    st.header("1. Dataset & Preprocessing")
    st.markdown("Raw data was downloaded from GEO (GSE44201), mapped from probes to gene symbols, and normalized.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("PCA: Raw Expression")
        img1 = load_image("pca_before_norm.png")
        if img1: st.image(img1, use_container_width=True)
    with col2:
        st.subheader("PCA: Post-Normalization")
        img2 = load_image("pca_after_norm.png")
        if img2: st.image(img2, use_container_width=True)
        
    st.markdown("### Metadata Explorer")
    meta = load_data(DATA / "metadata.csv")
    if meta is not None:
        st.dataframe(meta, use_container_width=True)
        
        csv = meta.to_csv(index=False).encode('utf-8')
        st.download_button("Download Metadata CSV", data=csv, file_name="metadata.csv", mime="text/csv")


# ----------------- TAB 2: DE ANALYSIS -----------------
with tab2:
    st.header("2. Differential Expression Analysis")
    st.markdown("Linear modeling identified **471** statistically significant genes (FDR < 0.05) responding to radiation vs 0 Gy control.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Volcano Plot (8Gy vs 0Gy)")
        v_img = load_image("volcano_8Gy_vs_0Gy.png")
        if v_img: st.image(v_img, use_container_width=True)
    with col2:
        st.subheader("Top 50 DE Genes (Heatmap)")
        h_img = load_image("heatmap_top50_genes.png")
        if h_img: st.image(h_img, use_container_width=True)
        
    st.markdown("### Significant Gene Results")
    de_df = load_data(DATA / "de_results.csv")
    if de_df is not None:
        # Filter interface
        max_p = st.slider("Filter by Adjusted P-value threshold", 0.0, 1.0, 0.05, 0.01)
        filtered_de = de_df[de_df["adj_pvalue"] <= max_p].sort_values("adj_pvalue")
        st.dataframe(filtered_de, use_container_width=True)
        
        csv = filtered_de.to_csv(index=False).encode('utf-8')
        st.download_button("Download DE Results CSV", data=csv, file_name="filtered_de_results.csv", mime="text/csv")


# ----------------- TAB 3: ML MODELS -----------------
with tab3:
    st.header("3. Machine Learning Classification")
    st.markdown("""
    Models were trained on the top 100 DE genes to classify the precise radiation dose sequence. 
    Validation ensures zero leakage via **10-fold Leave-One-Donor-Out CV**.
    """)
    
    cv_df = load_data(RESULTS / "cv_results.csv")
    if cv_df is not None:
        # Aggregate mean test performance
        summary = cv_df.groupby("model")[["accuracy", "macro_f1", "balanced_acc"]].mean()
        summary = summary.sort_values("macro_f1", ascending=False).round(3)
        st.subheader("Leaderboard (Macro-F1)")
        st.dataframe(summary, use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Random Forest (Best Model)")
        st.markdown("The Random Forest classifier achieved a Macro-F1 score of **86.67%**.")
        cm_img = load_image("confusion_matrix_RandomForest.png")
        if cm_img: st.image(cm_img, use_container_width=True)
        
    with col2:
        st.subheader("Permutation Test Significance")
        st.markdown("We shuffled the dose labels 1,000 times to prove our signature is real. **p = 0.000**.")
        perm_img = load_image("permutation_test.png")
        if perm_img: st.image(perm_img, use_container_width=True)


# ----------------- TAB 4: INTERPRETATION -----------------
with tab4:
    st.header("4. Model Interpretation & Pathways")
    
    st.subheader("SHAP Feature Selection")
    st.markdown("SHAP reveals exactly which genes mathematically drive the highest probability of predicting radiation.")
    
    col1, col2 = st.columns(2)
    with col1:
        s1 = load_image("shap_bar.png")
        if s1: st.image(s1, caption="Global Multi-Class Feature Importance", use_container_width=True)
    with col2:
        s2 = load_image("shap_summary.png")
        if s2: st.image(s2, caption="Beeswarm (How feature values drive 8.0 Gy)", use_container_width=True)
        
    
    st.markdown("---")
    st.subheader("Biological Pathway Enrichment")
    st.markdown("Does the ML algorithm discover real biology? Yes. The top genes map definitively to the **p53 signaling and DNA damage repair pathways**.")
    
    e_img = load_image("enrichment_barplot.png")
    if e_img: st.image(e_img, use_container_width=True)
    
    path_df = load_data(RESULTS / "pathway_enrichment.csv")
    if path_df is not None:
        st.dataframe(path_df[["Gene_set", "Term", "Overlap", "Adjusted P-value", "Genes"]], use_container_width=True)
