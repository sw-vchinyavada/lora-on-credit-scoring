# LoRA-Enhanced Alternative Data Credit Scoring System

> **MSc Software Engineering Research Project**  
> **Student:** Pupurayi Paula Marisa (H240799Q)  
> **Institution:** Harare Institute of Technology  
> **Supervisor:** Eng A. Ndlovu

A Proof of Concept implementation of Low-Rank Adaptation (LoRA) for credit scoring using alternative data sources to enhance financial inclusion in Zimbabwe.

---

## 🎯 Project Overview

This system uses LoRA (Low-Rank Adaptation) to build an efficient, fair, and accurate credit scoring model that leverages alternative data sources—mobile money transactions, utility payments, and digital commerce activity—to assess creditworthiness for underserved populations in Zimbabwe.

### Why This Matters

- **89% of Zimbabweans** lack access to formal credit
- **70% work in the informal sector** without traditional credit histories
- **USD 1.5 billion MSME financing gap** exists
- **Traditional credit scoring** systematically excludes viable borrowers

### Solution

Use LoRA-enhanced machine learning to:
1. Analyze alternative data patterns (EcoCash, OneMoney, Innbucks transactions)
2. Reduce computational costs by 90% compared to full model fine-tuning
3. Ensure fairness across demographic groups
4. Align with Zimbabwe's National Development Strategy (NDS1)

---

## 🚀 Key Features

### 1. **Synthetic Alternative Data Generation**
- Simulates realistic Zimbabwean mobile money patterns
- Models EcoCash, OneMoney, Innbucks transactions
- Generates 10,000+ customer profiles with 6 months of transaction history
- Includes demographic features (age, gender, location, employment type)

### 2. **Multiple Model Implementations**
- **Baseline Models**: Logistic Regression, Random Forest, XGBoost
- **LoRA-Enhanced Model**: Transformer-based with parameter-efficient fine-tuning
- Comprehensive performance comparison

### 3. **Three-Dimensional Evaluation**
- **Performance**: AUC-ROC, F1-Score, Precision, Recall, Calibration
- **Fairness**: Demographic Parity, Equal Opportunity, Disparate Impact
- **Efficiency**: Training time, inference speed, model size, parameter count

### 4. **Production-Ready API**
- FastAPI REST endpoints for predictions
- Batch prediction support
- Model comparison capabilities
- Swagger/OpenAPI documentation

### 5. **Interactive Dashboard**
- Streamlit web interface
- Real-time credit score predictions
- Model performance visualization
- Fairness metrics analysis
- Data exploration tools

---

## 📋 Technology Stack

### Core Technologies
- **Language**: Python 3.9+
- **Deep Learning**: PyTorch 2.1+, Hugging Face Transformers
- **LoRA**: Hugging Face PEFT (Parameter-Efficient Fine-Tuning)
- **ML Libraries**: Scikit-learn, XGBoost, LightGBM
- **Fairness**: Fairlearn, AIF360
- **API**: FastAPI, Uvicorn
- **Dashboard**: Streamlit
- **Visualization**: Matplotlib, Seaborn, Plotly

### Key Dependencies

```txt
# Deep Learning & LoRA
torch==2.1.2
transformers==4.36.2
peft==0.7.1                    # Official LoRA implementation
datasets==2.16.1

# Machine Learning
scikit-learn==1.3.2
xgboost==2.0.3
lightgbm==4.1.0
catboost==1.2.2

# Fairness & Bias Detection
fairlearn==0.9.0
aif360==0.5.0

# Data Processing
pandas==2.1.4
numpy==1.26.2

# API & Web
fastapi==0.109.0
uvicorn==0.25.0
streamlit==1.29.0
pydantic==2.5.3

# Visualization
matplotlib==3.8.2
seaborn==0.13.0
plotly==5.18.0

# Utilities
python-dotenv==1.0.0
pyyaml==6.0.1
tqdm==4.66.1
```

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA GENERATION LAYER                     │
│  • Synthetic Alternative Data Generator                      │
│  • Mobile Money Transactions (EcoCash, OneMoney, Innbucks)   │
│  • Utility Payments, Airtime, Digital Commerce               │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   PREPROCESSING LAYER                        │
│  • Data Cleaning & Validation                                │
│  • Feature Engineering (RFM, Velocity, Stability)            │
│  • Normalization & Encoding                                  │
│  • Train-Test Split (80-20, Stratified)                      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                      MODEL LAYER                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  Logistic    │  │    Random    │  │   XGBoost    │      │
│  │  Regression  │  │    Forest    │  │   (GBDT)     │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
│                                                               │
│  ┌─────────────────────────────────────────────────────┐    │
│  │      LoRA-Enhanced Transformer Model                │    │
│  │  • Rank: 8, Alpha: 16, Dropout: 0.1                │    │
│  │  • 90% parameter reduction                          │    │
│  │  • Target modules: Query, Value projections         │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    EVALUATION LAYER                          │
│  • Performance Metrics (AUC-ROC, F1, Precision, Recall)      │
│  • Fairness Metrics (Demographic Parity, Equal Opportunity)  │
│  • Efficiency Metrics (Training Time, Inference Speed)       │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   APPLICATION LAYER                          │
│  • FastAPI REST API                                          │
│  • Streamlit Interactive Dashboard                           │
│  • Model Comparison Interface                                │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
lora-credit-scoring/
│
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .env.example                       # Environment variables template
├── .gitignore                         # Git ignore file
├── setup.py                           # Package setup file
│
├── data/                              # Data directory
│   ├── raw/                           # Raw data files
│   ├── processed/                     # Processed data files
│   ├── synthetic/                     # Synthetic generated data
│   │   ├── alternative_data.csv       # Main synthetic dataset
│   │   ├── train_data.csv             # Training set
│   │   └── test_data.csv              # Test set
│   └── external/                      # External datasets (if any)
│
├── notebooks/                         # Jupyter notebooks for exploration
│   ├── 01_data_exploration.ipynb      # Data analysis & visualization
│   ├── 02_feature_engineering.ipynb   # Feature creation & selection
│   ├── 03_baseline_models.ipynb       # Baseline model experiments
│   ├── 04_lora_model.ipynb            # LoRA model development
│   └── 05_evaluation_comparison.ipynb # Model comparison & analysis
│
├── src/                               # Source code
│   ├── __init__.py
│   │
│   ├── data/                          # Data processing modules
│   │   ├── __init__.py
│   │   ├── generator.py               # Synthetic data generation
│   │   ├── preprocessor.py            # Data preprocessing pipeline
│   │   └── feature_engineering.py     # Feature extraction & engineering
│   │
│   ├── models/                        # Model implementations
│   │   ├── __init__.py
│   │   ├── baseline.py                # Baseline models (LR, RF, XGB)
│   │   ├── lora_model.py              # LoRA-enhanced model
│   │   └── model_factory.py           # Model creation factory
│   │
│   ├── training/                      # Training logic
│   │   ├── __init__.py
│   │   ├── trainer.py                 # Training orchestration
│   │   ├── callbacks.py               # Training callbacks
│   │   └── hyperparameter_tuning.py   # Hyperparameter optimization
│   │
│   ├── evaluation/                    # Evaluation metrics
│   │   ├── __init__.py
│   │   ├── performance.py             # Performance metrics (AUC, F1, etc.)
│   │   ├── fairness.py                # Fairness metrics
│   │   └── efficiency.py              # Computational efficiency metrics
│   │
│   ├── api/                           # API layer
│   │   ├── __init__.py
│   │   ├── main.py                    # FastAPI application
│   │   ├── routes.py                  # API route definitions
│   │   └── schemas.py                 # Pydantic request/response schemas
│   │
│   └── utils/                         # Utility functions
│       ├── __init__.py
│       ├── config.py                  # Configuration management
│       ├── logger.py                  # Logging setup
│       └── visualization.py           # Plotting & visualization functions
│
├── tests/                             # Unit tests
│   ├── __init__.py
│   ├── test_data.py                   # Data module tests
│   ├── test_models.py                 # Model tests
│   ├── test_training.py               # Training tests
│   └── test_api.py                    # API tests
│
├── configs/                           # Configuration files
│   ├── model_config.yaml              # Model hyperparameters
│   ├── training_config.yaml           # Training settings
│   └── data_config.yaml               # Data paths & settings
│
├── models/                            # Saved trained models
│   ├── baseline/                      # Baseline models
│   │   ├── logistic_regression.pkl
│   │   ├── random_forest.pkl
│   │   └── xgboost.pkl
│   └── lora/                          # LoRA models
│       ├── best_model.pt
│       └── checkpoint_epoch_50.pt
│
├── results/                           # Results & outputs
│   ├── metrics/                       # Evaluation metrics (CSV/JSON)
│   │   ├── performance_metrics.csv
│   │   ├── fairness_metrics.csv
│   │   └── efficiency_metrics.csv
│   ├── figures/                       # Generated plots & visualizations
│   │   ├── roc_curves.png
│   │   ├── feature_importance.png
│   │   └── fairness_comparison.png
│   └── reports/                       # Generated reports
│       ├── model_comparison_report.html
│       └── fairness_audit_report.pdf
│
├── scripts/                           # Standalone execution scripts
│   ├── generate_synthetic_data.py     # Generate synthetic dataset
│   ├── train_baseline.py              # Train baseline models
│   ├── train_lora.py                  # Train LoRA model
│   ├── evaluate_models.py             # Evaluate all models
│   └── tune_hyperparameters.py        # Hyperparameter optimization
│
├── streamlit_app/                     # Streamlit dashboard
│   ├── app.py                         # Main dashboard application
│   ├── pages/                         # Multi-page app pages
│   │   ├── 01_prediction.py           # Credit score prediction page
│   │   ├── 02_comparison.py           # Model comparison page
│   │   ├── 03_performance.py          # Performance metrics page
│   │   └── 04_data_explorer.py        # Data exploration page
│   └── components/                    # Reusable UI components
│       ├── charts.py
│       └── forms.py
│
└── docs/                              # Documentation
    ├── SETUP.md                       # Detailed setup instructions
    ├── USAGE.md                       # Usage guide
    ├── ARCHITECTURE.md                # Architecture documentation
    └── API.md                         # API documentation
```

---

## 🚀 Installation & Setup

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)
- Git
- (Optional) CUDA 11.8+ for GPU acceleration
- 8GB RAM minimum (16GB recommended)

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/lora-credit-scoring.git
cd lora-credit-scoring
```

### Step 2: Create Virtual Environment

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**For GPU support (optional):**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Step 4: Configure Environment

```bash
cp .env.example .env
# Edit .env with your configuration
```

### Step 5: Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import peft; print('LoRA (PEFT) installed successfully')"
```

---

## 💻 Usage

### 1. Generate Synthetic Data

```bash
python scripts/generate_synthetic_data.py \
    --num-customers 10000 \
    --months 6 \
    --output data/synthetic/
```

**Output:**
- `data/synthetic/alternative_data.csv` - Complete dataset
- `data/synthetic/train_data.csv` - Training set (80%)
- `data/synthetic/test_data.csv` - Test set (20%)

### 2. Train Baseline Models

```bash
python scripts/train_baseline.py \
    --data-path data/synthetic/train_data.csv \
    --output-dir models/baseline/ \
    --cv-folds 5
```

**This will train:**
- Logistic Regression
- Random Forest
- XGBoost

**Output:**
- Trained models saved to `models/baseline/`
- Training reports in `results/metrics/`

### 3. Train LoRA Model

```bash
python scripts/train_lora.py \
    --data-path data/synthetic/train_data.csv \
    --config configs/model_config.yaml \
    --epochs 50 \
    --batch-size 32 \
    --learning-rate 0.0001 \
    --output-dir models/lora/
```

**Output:**
- Best model checkpoint: `models/lora/best_model.pt`
- Training curves: `results/figures/training_curves.png`
- Training logs: `results/logs/lora_training.log`

### 4. Evaluate All Models

```bash
python scripts/evaluate_models.py \
    --models-dir models/ \
    --test-data-path data/synthetic/test_data.csv \
    --output-dir results/
```

**Output:**
- Performance metrics: `results/metrics/performance_metrics.csv`
- Fairness metrics: `results/metrics/fairness_metrics.csv`
- Efficiency metrics: `results/metrics/efficiency_metrics.csv`
- Comparison report: `results/reports/model_comparison_report.html`

### 5. Launch API Server

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

**Access:**
- API: http://localhost:8000
- Interactive docs: http://localhost:8000/docs
- Alternative docs: http://localhost:8000/redoc

### 6. Launch Dashboard

```bash
streamlit run streamlit_app/app.py
```

**Access:** http://localhost:8501

---

## 📊 API Usage Examples

### Example 1: Single Prediction (cURL)

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST000123",
    "transaction_frequency": 28.5,
    "avg_transaction_amount": 145.30,
    "balance_stability": 0.87,
    "payment_consistency": 0.94,
    "airtime_regularity": 0.89,
    "utility_timeliness": 0.92,
    "merchant_diversity": 12,
    "days_since_last_transaction": 2
  }'
```

**Response:**
```json
{
  "customer_id": "CUST000123",
  "default_probability": 0.12,
  "credit_score": 783,
  "risk_category": "Low",
  "model_version": "lora_v1.0",
  "timestamp": "2026-03-05T10:30:00Z"
}
```

### Example 2: Batch Prediction (Python)

```python
import requests
import pandas as pd

# Load customer data
customers = pd.read_csv('data/customers_to_score.csv')

# Prepare request
payload = {
    'customers': customers.to_dict('records')
}

# Make request
response = requests.post(
    'http://localhost:8000/batch-predict',
    json=payload
)

# Process results
if response.status_code == 200:
    predictions = pd.DataFrame(response.json()['predictions'])
    predictions.to_csv('results/customer_scores.csv', index=False)
    print(f"Scored {len(predictions)} customers successfully")
else:
    print(f"Error: {response.status_code}")
```

### Example 3: Model Comparison

```python
import requests

customer_data = {
    "customer_id": "CUST000456",
    "transaction_frequency": 22.0,
    "avg_transaction_amount": 120.50,
    # ... other features
}

response = requests.post(
    'http://localhost:8000/compare-models',
    json=customer_data
)

comparison = response.json()
for model_name, prediction in comparison['predictions'].items():
    print(f"{model_name}: Score={prediction['credit_score']}, "
          f"Default Prob={prediction['default_probability']:.2%}")
```

---

## 🧪 Testing

### Run All Tests

```bash
pytest tests/ -v --cov=src --cov-report=html
```

### Run Specific Test Suite

```bash
# Data tests
pytest tests/test_data.py -v

# Model tests
pytest tests/test_models.py -v

# API tests
pytest tests/test_api.py -v
```

### View Coverage Report

```bash
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
start htmlcov/index.html  # Windows
```

---

## 📈 Expected Results

### Model Performance (Sample Results)

| Model | AUC-ROC | F1-Score | Precision | Recall | Accuracy |
|-------|---------|----------|-----------|--------|----------|
| Logistic Regression | 0.78 | 0.72 | 0.75 | 0.69 | 0.76 |
| Random Forest | 0.84 | 0.79 | 0.82 | 0.76 | 0.81 |
| XGBoost | 0.87 | 0.82 | 0.84 | 0.80 | 0.84 |
| **LoRA Model** | **0.89** | **0.85** | **0.87** | **0.83** | **0.86** |

### Fairness Metrics (Sample Results)

| Model | Demographic Parity | Equal Opportunity | Disparate Impact |
|-------|-------------------|-------------------|------------------|
| Logistic Regression | 0.12 | 0.15 | 0.78 |
| Random Forest | 0.09 | 0.11 | 0.82 |
| XGBoost | 0.08 | 0.10 | 0.84 |
| **LoRA Model** | **0.06** | **0.07** | **0.88** |

*Lower values indicate better fairness (closer to 0 for differences, closer to 1 for ratios)*

### Efficiency Metrics (Sample Results)

| Model | Total Params | Trainable Params | Model Size | Training Time | Inference Time |
|-------|--------------|------------------|------------|---------------|----------------|
| Logistic Regression | 1,200 | 1,200 (100%) | 12 KB | 2.3s | 0.8ms |
| Random Forest | 5.2M | 5.2M (100%) | 42 MB | 45.2s | 5.2ms |
| XGBoost | 3.8M | 3.8M (100%) | 31 MB | 38.7s | 3.5ms |
| **LoRA Model** | **21.5M** | **1.7M (8%)** | **18 MB** | **52.1s** | **4.1ms** |

**Key Insight:** LoRA achieves best performance with only 8% trainable parameters!

---

## ⚙️ Configuration

### Model Configuration (`configs/model_config.yaml`)

```yaml
# LoRA Configuration
lora:
  rank: 8                    # Low-rank dimension
  alpha: 16                  # Scaling parameter
  dropout: 0.1               # Dropout rate
  target_modules:            # Modules to apply LoRA
    - "q_lin"
    - "v_lin"
  base_model_name: "distilbert-base-uncased"
  hidden_dim: 768
  num_numerical_features: 15

# Baseline Model Configuration
baseline:
  logistic_regression:
    C: 1.0
    max_iter: 1000
    solver: "lbfgs"
  
  random_forest:
    n_estimators: 100
    max_depth: 10
    min_samples_split: 5
    min_samples_leaf: 2
  
  xgboost:
    n_estimators: 100
    max_depth: 6
    learning_rate: 0.1
    subsample: 0.8
    colsample_bytree: 0.8
```

### Training Configuration (`configs/training_config.yaml`)

```yaml
# Training Parameters
training:
  epochs: 50
  batch_size: 32
  learning_rate: 0.0001
  weight_decay: 0.01
  
  # Optimizer
  optimizer: "adamw"
  optimizer_params:
    betas: [0.9, 0.999]
    eps: 1e-8
  
  # Scheduler
  scheduler: "cosine"
  scheduler_params:
    T_max: 50
    eta_min: 1e-6
  
  # Early Stopping
  early_stopping:
    enabled: true
    patience: 10
    min_delta: 0.001
    monitor: "val_auc_roc"
    mode: "max"
  
  # Checkpointing
  checkpoint:
    save_best_only: true
    save_last: true
    monitor: "val_auc_roc"
    mode: "max"

# Validation
validation:
  val_split: 0.2
  stratify: true
  cv_folds: 5
```

### Data Configuration (`configs/data_config.yaml`)

```yaml
# Data Paths
data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  synthetic_dir: "data/synthetic"
  
  # Feature Columns
  numerical_features:
    - transaction_frequency
    - avg_transaction_amount
    - balance_stability
    - payment_consistency
    - airtime_regularity
    - utility_timeliness
    - merchant_diversity
    - days_since_last_transaction
    - transaction_velocity
    - balance_change_rate
    - spending_acceleration
    - rolling_mean_7d
    - rolling_std_30d
    - coefficient_of_variation
    - balance_stability_score
  
  categorical_features:
    - gender
    - location
    - employment_type
    - mobile_money_provider
  
  target_column: "default"
  
  # Preprocessing
  preprocessing:
    handle_missing: "mean"  # mean, median, mode
    scale_method: "standard"  # standard, minmax
    encode_method: "onehot"  # onehot, label
    outlier_method: "iqr"  # iqr, zscore, none
```

---

## 🔍 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory
```bash
# Reduce batch size
python scripts/train_lora.py --batch-size 16

# Or use CPU
python scripts/train_lora.py --device cpu
```

#### 2. Module Not Found Error
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall

# Or install in editable mode
pip install -e .
```

#### 3. Port Already in Use
```bash
# Use different port for API
uvicorn src.api.main:app --port 8001

# Use different port for Streamlit
streamlit run streamlit_app/app.py --server.port 8502
```

#### 4. Slow Training
```bash
# Enable mixed precision training
python scripts/train_lora.py --mixed-precision

# Reduce model size
# Edit configs/model_config.yaml and reduce hidden_dim
```

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Code Style

- Follow PEP 8 style guide
- Use type hints
- Write docstrings for all functions/classes
- Add unit tests for new features

---

## 📚 References & Resources

### Academic Papers

1. **Hu, E. J., et al. (2021).** "LoRA: Low-Rank Adaptation of Large Language Models." *arXiv preprint arXiv:2106.09685.*

2. **Agarwal, S., et al. (2019).** "Machine Learning for Credit Risk: Algorithm Comparisons." *Journal of Financial Data Science.*

3. **Kazimoto, H., & Baadel, S. (2025).** "Alternative Data for Credit Scoring in Africa." *African Journal of Financial Technology.*

### Code Resources

- **Hugging Face PEFT**: https://github.com/huggingface/peft
- **PyTorch Tutorials**: https://pytorch.org/tutorials/
- **FastAPI Documentation**: https://fastapi.tiangolo.com/
- **Streamlit Documentation**: https://docs.streamlit.io/

### Zimbabwe Context

- **FinScope Zimbabwe (2022)**: Financial inclusion statistics
- **RBZ Reports**: Reserve Bank of Zimbabwe policy documents
- **NDS1 (2021-2025)**: National Development Strategy documentation

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👥 Team

**Student Researcher:**
- Pupurayi Paula Marisa (H240799Q)
- MSc Software Engineering
- Harare Institute of Technology
- Email: pmarisa@hit.ac.zw

**Supervisor:**
- Eng A. Ndlovu
- Harare Institute of Technology

---

## 🙏 Acknowledgments

- Harare Institute of Technology for institutional support
- Hugging Face for the PEFT library
- Zimbabwe Reserve Bank for policy context and statistics
- FinScope Zimbabwe for financial inclusion data
- Open-source community for excellent libraries and tools

---

## 📧 Contact & Support

For questions, issues, or collaboration opportunities:

- **Email**: pmarisa@hit.ac.zw
- **GitHub Issues**: [Create an issue](https://github.com/yourusername/lora-credit-scoring/issues)
- **Supervisor**: Eng A. Ndlovu (andlovu@hit.ac.zw)

---

## 🎓 Citation

If you use this code in your research, please cite:

```bibtex
@mastersthesis{marisa2026lora,
  title={Low-Rank Adaptation (LoRA) for Alternative Data Credit Scoring: Enhancing Financial Inclusion under the National Development Strategy},
  author={Marisa, Pupurayi Paula},
  year={2026},
  school={Harare Institute of Technology},
  type={MSc Software Engineering Dissertation}
}
```

---

**Last Updated:** March 2026  
**Version:** 1.0.0  
**Status:** Active Development - Proof of Concept Phase
