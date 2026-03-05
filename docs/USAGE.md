# Usage Guide — How to Use the Project

This document explains how to use each part of the LoRA Credit Scoring project after setup.

---

## 1. Data

### German Credit (UCI — default)

- **Source:** UCI Machine Learning Repository
- **Size:** 1,000 rows, 24 features
- **Task:** Binary classification (good/bad credit)
- **Download:** `python scripts/generate_data.py --dataset german_credit`

### Zimbabwe Synthetic Data

- **Source:** Generated in the project
- **Simulates:** EcoCash, OneMoney, Innbucks transaction patterns
- **Generate:** `python scripts/generate_data.py --dataset zimbabwe --num-customers 5000`

---

## 2. Training

### What Gets Trained

1. **Logistic Regression** — baseline
2. **Random Forest** — baseline
3. **XGBoost** — baseline
4. **LoRA model** — DistilBERT + LoRA

### Training Output

After training you will have:

- `models/baseline/logistic_regression.pkl`
- `models/baseline/random_forest.pkl`
- `models/baseline/gradient_boosting.pkl`
- `models/lora/best_model.pt`
- `models/preprocessor.pkl`
- `results/metrics/training_results.json`

### Using a GPU

```bash
python scripts/train_all.py --data-path german_credit --device cuda
```

---

## 3. Dashboard

### Starting the Dashboard

```bash
streamlit run streamlit_app/app.py
```

### Dashboard Pages

| Page | Purpose |
|------|---------|
| **Overview** | Project summary, problem, architecture |
| **Live Prediction** | Get credit score for a sample (use sample index 0–999) |
| **Model Comparison** | AUC, F1 for all models |
| **Research Summary** | Contributions and references for the panel |
| **Run Pipeline** | Copy-paste commands for setup and run |

---

## 4. Jupyter Notebook

### Running the Demo Notebook

```bash
jupyter notebook notebooks/00_Dissertation_Demo.ipynb
```

**Or** open `notebooks/00_Dissertation_Demo.ipynb` in Cursor/VS Code and run cells.

**Contents:**
1. Load German Credit
2. Preprocess data
3. Train baselines
4. Train LoRA
5. Compare results

---

## 5. Configuration

### Config Files

- `configs/model_config.yaml` — LoRA rank, alpha, dropout, baseline settings
- `configs/training_config.yaml` — Epochs, batch size, learning rate
- `configs/data_config.yaml` — Dataset choices and paths

### Changing Settings

Edit the YAML files, then run `train_all.py` again. Config changes are used on the next training run.

---

## 6. Results

### Where Results Are Stored

| Path | Contents |
|------|----------|
| `results/metrics/training_results.json` | AUC, F1, accuracy per model |
| `models/` | Trained model files |

### Reading Results (Python)

```python
import json
with open("results/metrics/training_results.json") as f:
    results = json.load(f)
print(results)
```

---

## 7. Using Trained Models in Code

```python
import numpy as np
from src.data import load_dataset, DataPreprocessor
from src.models import LoRACreditScorer, LogisticRegressionModel
import joblib

# Load data and preprocessor
df = load_dataset("german_credit")
prep = DataPreprocessor.load("models/preprocessor.pkl")
X = prep.transform(df[prep.feature_columns_])

# LoRA prediction
lora = LoRACreditScorer.load_pretrained("models/lora/best_model.pt")
proba = lora.predict_proba_numpy(X[:5])  # First 5 samples

# Baseline prediction
lr = LogisticRegressionModel()
lr.load_model("models/baseline/logistic_regression.pkl")
pred = lr.predict_proba(X[:5])
```
