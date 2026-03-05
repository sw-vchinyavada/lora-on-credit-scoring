"""
LoRA Credit Scoring - Dissertation Presentation Dashboard

A presentation-friendly Streamlit app for the MSc dissertation panel.
Walks through: Problem → Solution → Models → Results → Live Demo
"""

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Page config - professional academic theme
st.set_page_config(
    page_title="LoRA Credit Scoring | MSc Dissertation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for presentation polish
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    .main { background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%); }
    .stApp { background: #0f172a; }
    h1, h2, h3 { 
        font-family: 'DM Sans', sans-serif; 
        color: #f8fafc !important;
        border-bottom: 2px solid #3b82f6;
        padding-bottom: 0.3em;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #3b82f6;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
    .highlight-box {
        background: rgba(59, 130, 246, 0.15);
        border: 1px solid #3b82f6;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-badge {
        background: #059669;
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.9rem;
    }
    div[data-testid="stSidebar"] {
        background: #1e293b;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("📊 LoRA Credit Scoring")
st.sidebar.markdown("**MSc Dissertation Demo**")
st.sidebar.markdown("*Pupurayi Paula Marisa | H240799Q*")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "📈 Live Prediction", "📊 Model Comparison", "🔬 Research Summary", "📋 Run Pipeline"]
)

# ============ OVERVIEW ============
if page == "🏠 Overview":
    st.title("LoRA-Enhanced Alternative Data Credit Scoring")
    st.subheader("Enhancing Financial Inclusion in Zimbabwe")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### 🎯 The Problem
        - **89%** of Zimbabweans lack access to formal credit
        - **70%** work in the informal sector (no credit history)
        - Traditional scoring excludes viable borrowers
        
        ### 💡 Our Solution
        Use **LoRA** (Low-Rank Adaptation) to build an efficient credit scoring model that:
        1. Analyzes **alternative data** (mobile money, utility payments)
        2. Achieves **~90% parameter reduction** vs full fine-tuning
        3. Ensures **fairness** across demographic groups
        """)
    
    with col2:
        st.markdown("""
        ### 🏗️ Architecture
        
        ```
        Data → Preprocess → [LR | RF | XGB | LoRA] → Evaluation
        ```
        
        **Models Compared:**
        | Model | Type | Parameters |
        |-------|------|------------|
        | Logistic Regression | Baseline | ~1K |
        | Random Forest | Baseline | ~5M |
        | XGBoost | Baseline | ~4M |
        | **LoRA (DistilBERT)** | **Proposed** | **~8% trainable** |
        """)
    
    st.markdown("---")
    st.markdown("### 📚 Dataset: German Credit (UCI)")
    st.markdown("""
    We use the **Statlog German Credit Dataset** from UCI ML Repository — a well-established 
    benchmark in credit scoring research (Hofmann, 1994). 1,000 instances, 24 features, 
    binary classification (good/bad credit risk).
    """)

# ============ LIVE PREDICTION ============
elif page == "📈 Live Prediction":
    st.title("Live Credit Score Prediction")
    st.markdown("Enter feature values to get a prediction from the trained models.")
    
    # Check if models exist
    models_dir = Path("models")
    
    if (models_dir / "lora" / "best_model.pt").exists():
        col1, col2 = st.columns([1, 2])
        with col1:
            st.subheader("Input Features")
            try:
                from src.data import load_dataset, DataPreprocessor
                import numpy as np
                prep = DataPreprocessor.load(str(models_dir / "preprocessor.pkl"))
                # Load dataset that matches the preprocessor (trained on German Credit vs Zimbabwe)
                if prep.feature_columns_ and prep.feature_columns_[0].startswith("attr_"):
                    df = load_dataset("german_credit")
                else:
                    zimbabwe_path = Path("data/synthetic/zimbabwe_alternative_data.csv")
                    if not zimbabwe_path.exists():
                        zimbabwe_path = Path("data/synthetic/zimbabwe_alternative_train.csv")
                    df = load_dataset(str(zimbabwe_path)) if zimbabwe_path.exists() else load_dataset("german_credit")
                idx = st.number_input("Sample index (0-999)", 0, min(999, len(df)-1), 0)
                sample = df[[c for c in prep.feature_columns_ if c in df.columns]].iloc[idx:idx+1]
                X_scaled = prep.transform(sample)
                if X_scaled.shape[1] < 24:
                    X_scaled = np.pad(X_scaled, ((0,0),(0,24-X_scaled.shape[1])), constant_values=0)
                elif X_scaled.shape[1] > 24:
                    X_scaled = X_scaled[:, :24]
                st.caption(f"Using sample {idx} from dataset. Change index for different customer.")
            except Exception as ex:
                st.error(f"Load data first: {ex}")
                X_scaled = None
        
        with col2:
            if X_scaled is not None:
                try:
                    from src.models import LoRACreditScorer
                    lora = LoRACreditScorer.load_pretrained(str(models_dir / "lora" / "best_model.pt"))
                    proba = lora.predict_proba_numpy(X_scaled)[0]
                    score = int(850 - proba * 550)
                    risk = "Low" if proba < 0.3 else "Medium" if proba < 0.6 else "High"
                    st.metric("Default Probability", f"{proba:.1%}")
                    st.metric("Credit Score (0-850)", score)
                    st.metric("Risk Category", risk)
                    st.progress(float(proba))
                    st.caption("Higher bar = higher default risk")
                except Exception as e:
                    st.warning(f"Load models first: `python scripts/train_all.py`")
                    st.code(str(e))
    else:
        st.info("Run training first: `python scripts/train_all.py --data-path german_credit`")

# ============ MODEL COMPARISON ============
elif page == "📊 Model Comparison":
    st.title("Model Performance Comparison")
    
    results_path = Path("results/metrics/training_results.json")
    if results_path.exists():
        import json
        with open(results_path) as f:
            results = json.load(f)
        
        cols = st.columns(len(results))
        for i, (name, m) in enumerate(results.items()):
            with cols[i]:
                st.metric(name.replace("_", " ").title(), f"AUC: {m['auc_roc']:.3f}")
                st.caption(f"F1: {m['f1']:.3f}")
        
        st.markdown("---")
        # Bar chart
        import plotly.express as px
        import pandas as pd
        df = pd.DataFrame([
            {"Model": k, "AUC-ROC": v["auc_roc"], "F1-Score": v["f1"]}
            for k, v in results.items()
        ])
        fig = px.bar(df, x="Model", y=["AUC-ROC", "F1-Score"], barmode="group", color_discrete_sequence=["#3b82f6", "#10b981"])
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run training first to see comparison.")

# ============ RESEARCH SUMMARY ============
elif page == "🔬 Research Summary":
    st.title("Research Summary for Panel")
    
    st.markdown("""
    ### Key Contributions
    1. **LoRA for Credit Scoring**: First application of parameter-efficient fine-tuning (LoRA) 
       to credit risk classification using tabular alternative data.
    2. **Real Benchmark**: Uses UCI German Credit Dataset — citable, reproducible.
    3. **Triple Evaluation**: Performance (AUC, F1), Fairness (demographic parity), Efficiency (params, time).
    
    ### Why LoRA?
    - **Efficiency**: Train only ~8% of parameters vs 100% in full fine-tuning
    - **Scalability**: Run on CPU/laptop — no GPU required for inference
    - **Interpretability**: Smaller update matrices easier to analyze
    
    ### References
    - Hu et al. (2021) *LoRA: Low-Rank Adaptation of Large Language Models*
    - Hofmann (1994) *Statlog German Credit Data* — UCI ML Repository
    - Zimbabwe NDS1 (2021-2025) — National Development Strategy
    """)

# ============ RUN PIPELINE ============
elif page == "📋 Run Pipeline":
    st.title("How to Run")
    st.markdown("Run these commands in your terminal, in order. Use **python3**.")
    
    st.code("""
# 1. Create and activate virtual environment (one-time)
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies (one-time)
pip install -r requirements.txt

# 3. Download German Credit dataset (one-time)
python3 scripts/generate_data.py --dataset german_credit

# 4. Train all models (baselines + LoRA)
python3 scripts/train_all.py --data-path german_credit --epochs 15

# 5. Launch this dashboard
streamlit run streamlit_app/app.py
    """, language="bash")
    
    st.markdown("**After step 4:** Open http://localhost:8501 in your browser.")
    st.markdown("---")
    st.markdown("**Expected runtime:** ~5–10 minutes on CPU")
    st.markdown("**Full docs:** See `docs/QUICKSTART.md` and `docs/COMMANDS.md`")

st.sidebar.markdown("---")
st.sidebar.caption("Harare Institute of Technology | Supervisor: Eng A. Ndlovu")
