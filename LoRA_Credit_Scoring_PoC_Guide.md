# LoRA-Enhanced Alternative Data Credit Scoring - Proof of Concept Guide

## Executive Summary

This guide provides a complete roadmap for building a Proof of Concept (PoC) of your LoRA-enhanced credit scoring system using Python. It includes Cursor AI prompts, architecture design, real models to adopt, and a complete implementation plan.

---

## Table of Contents

1. [Project Architecture Overview](#project-architecture-overview)
2. [Technology Stack](#technology-stack)
3. [Real Models to Adopt](#real-models-to-adopt)
4. [Project Structure](#project-structure)
5. [Cursor AI Prompts (Sequential)](#cursor-ai-prompts-sequential)
6. [Implementation Phases](#implementation-phases)
7. [Sample Code Snippets](#sample-code-snippets)
8. [Testing Strategy](#testing-strategy)
9. [Deployment Considerations](#deployment-considerations)

---

## Project Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA LAYER                                │
│  - Synthetic Alternative Data Generator                      │
│  - Mobile Money Transactions (EcoCash simulation)            │
│  - Utility Payments, Digital Commerce, Airtime purchases     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                PREPROCESSING LAYER                           │
│  - Data Cleaning & Validation                                │
│  - Feature Engineering (RFM, Velocity, Stability)            │
│  - Normalization & Encoding                                  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  MODEL LAYER                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  Baseline 1  │  │  Baseline 2  │  │  Baseline 3  │      │
│  │   Logistic   │  │    Random    │  │   Gradient   │      │
│  │  Regression  │  │    Forest    │  │   Boosting   │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
│                                                               │
│  ┌─────────────────────────────────────────────────────┐    │
│  │         LoRA-Enhanced Deep Learning Model           │    │
│  │  (Transformer-based with LoRA adaptation)           │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                EVALUATION LAYER                              │
│  - Performance Metrics (AUC-ROC, F1, Precision, Recall)      │
│  - Fairness Metrics (Demographic Parity, Equal Opportunity)  │
│  - Efficiency Metrics (Training Time, Inference Speed)       │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   API LAYER                                  │
│  - FastAPI REST endpoints                                    │
│  - Credit score prediction endpoint                          │
│  - Model comparison dashboard                                │
└─────────────────────────────────────────────────────────────┘
```

---

## Technology Stack

### Core Python Libraries

```python
# Data Processing
pandas==2.1.4
numpy==1.26.2
scikit-learn==1.3.2

# Machine Learning Models
xgboost==2.0.3
lightgbm==4.1.0
catboost==1.2.2

# Deep Learning & LoRA
torch==2.1.2
transformers==4.36.2
peft==0.7.1  # Parameter-Efficient Fine-Tuning (includes LoRA)
datasets==2.16.1

# Alternative: TensorFlow + KerasNLP
tensorflow==2.15.0
keras-nlp==0.6.3

# Fairness & Bias Detection
fairlearn==0.9.0
aif360==0.5.0

# API & Web Interface
fastapi==0.109.0
uvicorn==0.25.0
streamlit==1.29.0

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

## Real Models to Adopt

### 1. **LoRA Implementation - Hugging Face PEFT**

**Model:** `peft` library by Hugging Face (Official LoRA implementation)

**Why:** Industry-standard, well-maintained, excellent documentation

**GitHub:** https://github.com/huggingface/peft

**Usage:**
```python
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForSequenceClassification

# Base model for tabular data
base_model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",  # Can be replaced with TabTransformer
    num_labels=2  # Binary classification: default/non-default
)

# LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,  # Rank of low-rank matrices
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["q_lin", "v_lin"]  # Which layers to apply LoRA
)

# Apply LoRA
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()  # Shows parameter reduction
```

### 2. **Tabular Deep Learning - TabTransformer**

**Model:** `pytorch-tabular` or custom TabTransformer

**Why:** Specifically designed for tabular data (like credit scoring features)

**GitHub:** https://github.com/manujosephv/pytorch_tabular

**Alternative:** FT-Transformer (Feature Tokenizer + Transformer)

**Paper:** "Revisiting Deep Learning Models for Tabular Data" (2021)

**Usage:**
```python
from pytorch_tabular import TabularModel
from pytorch_tabular.models import FTTransformerConfig

model_config = FTTransformerConfig(
    task="classification",
    learning_rate=1e-3,
    metrics=["auroc", "f1"],
    metrics_params=[{}, {}]
)
```

### 3. **Baseline Models - Scikit-learn & XGBoost**

**Models:**
- `sklearn.linear_model.LogisticRegression`
- `sklearn.ensemble.RandomForestClassifier`
- `xgboost.XGBClassifier`
- `lightgbm.LGBMClassifier`

**Why:** Industry-proven, interpretable, fast training

### 4. **Fairness Evaluation - Fairlearn & AIF360**

**Libraries:**
- **Fairlearn** (Microsoft): https://fairlearn.org/
- **AIF360** (IBM): https://aif360.mybluemix.net/

**Usage:**
```python
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric
```

### 5. **Synthetic Data Generation - SDV (Synthetic Data Vault)**

**Library:** `sdv` (MIT)

**Why:** Generate realistic synthetic financial data

**GitHub:** https://github.com/sdv-dev/SDV

**Usage:**
```python
from sdv.tabular import CTGAN

# Train on small real dataset, generate larger synthetic dataset
synthesizer = CTGAN()
synthesizer.fit(real_data)
synthetic_data = synthesizer.sample(num_rows=10000)
```

---

## Project Structure

```
lora-credit-scoring/
│
├── README.md                          # Project overview & setup
├── requirements.txt                   # Python dependencies
├── .env.example                       # Environment variables template
├── .gitignore                         # Git ignore file
│
├── data/                              # Data directory
│   ├── raw/                           # Raw data files
│   ├── processed/                     # Processed data files
│   ├── synthetic/                     # Synthetic generated data
│   └── external/                      # External datasets
│
├── notebooks/                         # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_lora_model.ipynb
│   └── 05_evaluation_comparison.ipynb
│
├── src/                               # Source code
│   ├── __init__.py
│   │
│   ├── data/                          # Data processing
│   │   ├── __init__.py
│   │   ├── generator.py               # Synthetic data generation
│   │   ├── preprocessor.py            # Data preprocessing
│   │   └── feature_engineering.py     # Feature extraction
│   │
│   ├── models/                        # Model implementations
│   │   ├── __init__.py
│   │   ├── baseline.py                # Baseline models (LR, RF, XGB)
│   │   ├── lora_model.py              # LoRA-enhanced model
│   │   └── model_factory.py           # Model creation factory
│   │
│   ├── training/                      # Training scripts
│   │   ├── __init__.py
│   │   ├── trainer.py                 # Training logic
│   │   └── callbacks.py               # Training callbacks
│   │
│   ├── evaluation/                    # Evaluation metrics
│   │   ├── __init__.py
│   │   ├── performance.py             # Performance metrics
│   │   ├── fairness.py                # Fairness metrics
│   │   └── efficiency.py              # Computational efficiency
│   │
│   ├── api/                           # API layer
│   │   ├── __init__.py
│   │   ├── main.py                    # FastAPI application
│   │   ├── routes.py                  # API routes
│   │   └── schemas.py                 # Pydantic schemas
│   │
│   └── utils/                         # Utility functions
│       ├── __init__.py
│       ├── config.py                  # Configuration management
│       ├── logger.py                  # Logging setup
│       └── visualization.py           # Plotting functions
│
├── tests/                             # Unit tests
│   ├── __init__.py
│   ├── test_data.py
│   ├── test_models.py
│   └── test_api.py
│
├── configs/                           # Configuration files
│   ├── model_config.yaml
│   ├── training_config.yaml
│   └── data_config.yaml
│
├── models/                            # Saved models
│   ├── baseline/
│   └── lora/
│
├── results/                           # Results & outputs
│   ├── metrics/
│   ├── figures/
│   └── reports/
│
├── scripts/                           # Standalone scripts
│   ├── train_baseline.py
│   ├── train_lora.py
│   ├── evaluate_models.py
│   └── generate_synthetic_data.py
│
└── streamlit_app/                     # Streamlit dashboard
    ├── app.py
    ├── pages/
    └── components/
```

---

## Cursor AI Prompts (Sequential)

Use these prompts in Cursor AI in the exact order below. Each builds on the previous one.

### Phase 1: Project Setup

#### Prompt 1: Initialize Project Structure
```
Create a Python project structure for a LoRA-enhanced credit scoring system with the following requirements:

1. Project name: lora-credit-scoring
2. Create directories: data/, src/, notebooks/, tests/, configs/, models/, results/, scripts/
3. Within src/, create subdirectories: data/, models/, training/, evaluation/, api/, utils/
4. Generate a comprehensive requirements.txt with:
   - pandas, numpy, scikit-learn
   - torch, transformers, peft
   - xgboost, lightgbm
   - fairlearn, aif360
   - fastapi, uvicorn, streamlit
   - matplotlib, seaborn, plotly
5. Create a .gitignore for Python projects
6. Create a README.md with project overview, setup instructions, and usage examples
7. Create a .env.example file with placeholders for configuration variables

Generate all files with appropriate content.
```

#### Prompt 2: Create Configuration Management
```
Create a configuration management system in src/utils/config.py with:

1. Load configurations from YAML files in configs/ directory
2. Support for:
   - Model configurations (LoRA rank, alpha, dropout, target modules)
   - Training configurations (batch size, learning rate, epochs, optimizer)
   - Data configurations (file paths, feature columns, target column)
3. Use dataclasses or Pydantic for type safety
4. Support environment variable overrides
5. Include validation for required fields
6. Add example YAML files in configs/ directory:
   - model_config.yaml
   - training_config.yaml
   - data_config.yaml

Provide complete implementation with type hints and docstrings.
```

### Phase 2: Data Generation & Processing

#### Prompt 3: Synthetic Data Generator
```
Create a synthetic alternative data generator in src/data/generator.py that simulates Zimbabwean mobile money and alternative data with:

1. Generate realistic transaction data with columns:
   - customer_id, transaction_date, transaction_amount, transaction_type
   - mobile_money_provider (EcoCash, OneMoney, Innbucks)
   - merchant_category, balance_before, balance_after
   - airtime_purchases, utility_payments, digital_commerce

2. Simulate patterns for:
   - Good borrowers: consistent transactions, regular payments, stable balances
   - Bad borrowers: irregular patterns, declining balances, missed payments

3. Include demographic features:
   - age, gender, location (Harare, Bulawayo, Chitungwiza, etc.)
   - employment_type (formal, informal, self-employed)
   - income_bracket

4. Generate 10,000 customer records with 6 months of transaction history
5. Create binary target variable: default (0/1)
6. Use realistic Zimbabwean context (USD currency, local provider names)
7. Add noise and realistic variance
8. Save to data/synthetic/alternative_data.csv

Include functions for:
- generate_customer_profiles()
- generate_transactions()
- calculate_default_probability()
- save_dataset()

Use numpy for randomization and pandas for data manipulation.
```

#### Prompt 4: Feature Engineering
```
Create a feature engineering pipeline in src/data/feature_engineering.py with:

1. RFM (Recency, Frequency, Monetary) features:
   - days_since_last_transaction
   - transaction_frequency (daily, weekly, monthly)
   - average_transaction_amount
   - total_transaction_volume

2. Velocity features:
   - transaction_velocity (transactions per day)
   - balance_change_rate
   - spending_acceleration

3. Stability features:
   - coefficient_of_variation for transaction amounts
   - balance_stability_score
   - payment_consistency_score

4. Behavioral features:
   - airtime_purchase_regularity
   - utility_payment_timeliness
   - merchant_diversity_score

5. Aggregate features:
   - rolling_mean_7d, rolling_mean_30d
   - rolling_std_7d, rolling_std_30d

6. Create FeatureEngineer class with:
   - fit() method to learn feature statistics
   - transform() method to apply transformations
   - fit_transform() method
   - get_feature_names() method

Use pandas and numpy. Include comprehensive docstrings and type hints.
```

#### Prompt 5: Data Preprocessor
```
Create a data preprocessing pipeline in src/data/preprocessor.py with:

1. DataPreprocessor class that handles:
   - Missing value imputation (mean for numerical, mode for categorical)
   - Outlier detection and treatment (IQR method, winsorization)
   - Categorical encoding (one-hot, label encoding)
   - Numerical scaling (StandardScaler, MinMaxScaler)
   - Train-test split with stratification
   - Feature selection (correlation analysis, feature importance)

2. Methods:
   - clean_data()
   - handle_missing_values()
   - encode_categorical()
   - scale_numerical()
   - split_data()
   - get_preprocessing_report()

3. Save preprocessing artifacts:
   - Fitted scalers
   - Encoding mappings
   - Feature names

4. Include data quality checks:
   - Check for data leakage
   - Validate feature distributions
   - Check class imbalance

Use scikit-learn for preprocessing. Save artifacts to data/processed/.
```

### Phase 3: Baseline Models

#### Prompt 6: Baseline Model Implementation
```
Create baseline model implementations in src/models/baseline.py with:

1. BaselineModel abstract class with methods:
   - train(X_train, y_train)
   - predict(X_test)
   - predict_proba(X_test)
   - save_model(path)
   - load_model(path)
   - get_feature_importance()

2. Implement three concrete classes:
   - LogisticRegressionModel
   - RandomForestModel
   - GradientBoostingModel (using XGBoost)

3. Each model should:
   - Use scikit-learn or xgboost
   - Include hyperparameter tuning with GridSearchCV or RandomizedSearchCV
   - Support cross-validation
   - Track training time
   - Save/load functionality using joblib

4. Add ModelComparison class to compare all baselines:
   - Train all models
   - Compare performance metrics
   - Generate comparison plots
   - Save results to CSV

Include comprehensive logging and error handling.
```

#### Prompt 7: Training Script for Baselines
```
Create a training script in scripts/train_baseline.py that:

1. Loads synthetic data from data/synthetic/
2. Applies feature engineering
3. Preprocesses data
4. Trains all three baseline models (Logistic Regression, Random Forest, XGBoost)
5. Performs hyperparameter tuning
6. Saves trained models to models/baseline/
7. Generates training reports with:
   - Training time for each model
   - Best hyperparameters found
   - Cross-validation scores
   - Feature importance plots

8. Use argparse for command-line arguments:
   - --data-path
   - --output-dir
   - --cv-folds
   - --random-state

9. Include progress bars using tqdm
10. Save comprehensive logs to results/logs/

Make it executable as: python scripts/train_baseline.py --data-path data/synthetic/alternative_data.csv
```

### Phase 4: LoRA Implementation

#### Prompt 8: LoRA Model Architecture
```
Create a LoRA-enhanced model in src/models/lora_model.py using Hugging Face PEFT library:

1. LoRACreditScorer class that:
   - Uses a Transformer-based architecture for tabular data
   - Applies LoRA adaptation using peft library
   - Supports binary classification (default/non-default)

2. Architecture components:
   - Numerical feature embeddings
   - Categorical feature embeddings
   - Multi-head attention layers with LoRA
   - Classification head

3. LoRA configuration:
   - Rank (r) = 8
   - Alpha = 16
   - Dropout = 0.1
   - Target modules: query, value projection layers

4. Methods:
   - __init__(config)
   - forward(features)
   - train_step(batch)
   - validate_step(batch)
   - save_pretrained(path)
   - load_pretrained(path)
   - count_parameters() - show trainable vs frozen parameters

5. Use PyTorch and Hugging Face transformers/peft
6. Include detailed comments explaining LoRA mechanism
7. Add parameter count comparison (full fine-tuning vs LoRA)

Reference: https://github.com/huggingface/peft
```

#### Prompt 9: LoRA Training Pipeline
```
Create a training pipeline in src/training/trainer.py for the LoRA model:

1. LoRATrainer class with:
   - Training loop with early stopping
   - Validation loop
   - Learning rate scheduling (cosine annealing)
   - Gradient clipping
   - Mixed precision training (optional)

2. Features:
   - Track metrics per epoch (loss, accuracy, AUC-ROC)
   - Save best model checkpoint
   - Resume from checkpoint
   - TensorBoard logging
   - Progress bars with tqdm

3. Methods:
   - train_epoch()
   - validate_epoch()
   - fit(train_loader, val_loader, epochs)
   - evaluate(test_loader)
   - save_checkpoint()
   - load_checkpoint()

4. Include callbacks:
   - EarlyStopping
   - ModelCheckpoint
   - LearningRateLogger

5. Use PyTorch DataLoader for batching
6. Track training time and memory usage

Provide complete implementation with type hints and docstrings.
```

#### Prompt 10: LoRA Training Script
```
Create a training script in scripts/train_lora.py that:

1. Loads preprocessed data
2. Creates PyTorch datasets and dataloaders
3. Initializes LoRA model with configuration from configs/model_config.yaml
4. Sets up optimizer (AdamW) and scheduler
5. Trains the model using LoRATrainer
6. Saves the trained model to models/lora/
7. Generates training curves (loss, accuracy, AUC-ROC over epochs)
8. Saves training history to results/metrics/

Command-line arguments:
- --data-path
- --config-path
- --output-dir
- --epochs (default: 50)
- --batch-size (default: 32)
- --learning-rate (default: 1e-4)
- --device (cuda/cpu)

Include:
- GPU/CPU detection
- Reproducibility (set seeds)
- Comprehensive logging
- Error handling

Make it executable as: python scripts/train_lora.py --epochs 50 --batch-size 32
```

### Phase 5: Evaluation & Comparison

#### Prompt 11: Performance Metrics
```
Create performance evaluation module in src/evaluation/performance.py:

1. PerformanceEvaluator class with methods to calculate:

   Classification Metrics:
   - Accuracy, Precision, Recall, F1-Score
   - AUC-ROC, AUC-PR
   - Confusion Matrix
   - Classification Report

   Calibration Metrics:
   - Brier Score
   - Log Loss
   - Calibration Curve

   Threshold Analysis:
   - Optimal threshold based on F1, Youden's J
   - Precision-Recall tradeoff curve
   - ROC curve

2. Methods:
   - calculate_all_metrics(y_true, y_pred, y_proba)
   - plot_confusion_matrix()
   - plot_roc_curve()
   - plot_precision_recall_curve()
   - plot_calibration_curve()
   - generate_performance_report()

3. Support comparison across multiple models
4. Save plots to results/figures/
5. Save metrics to results/metrics/performance_metrics.csv

Use scikit-learn metrics and matplotlib/seaborn for visualization.
```

#### Prompt 12: Fairness Metrics
```
Create fairness evaluation module in src/evaluation/fairness.py:

1. FairnessEvaluator class using Fairlearn and AIF360:

   Fairness Metrics:
   - Demographic Parity Difference
   - Equal Opportunity Difference
   - Equalized Odds Difference
   - Disparate Impact Ratio
   - Statistical Parity Difference

2. Sensitive attributes to analyze:
   - Gender (male/female)
   - Age groups (18-25, 26-35, 36-50, 50+)
   - Location (urban/rural)
   - Employment type (formal/informal)

3. Methods:
   - calculate_fairness_metrics(y_true, y_pred, sensitive_features)
   - plot_fairness_comparison()
   - generate_fairness_report()
   - check_bias_thresholds()

4. Visualization:
   - Fairness metric bar charts by group
   - Confusion matrix by sensitive group
   - Prediction distribution by group

5. Generate fairness report with recommendations

Use fairlearn and aif360 libraries. Save results to results/metrics/fairness_metrics.csv
```

#### Prompt 13: Efficiency Metrics
```
Create efficiency evaluation module in src/evaluation/efficiency.py:

1. EfficiencyEvaluator class to measure:

   Training Efficiency:
   - Total training time
   - Time per epoch
   - GPU/CPU memory usage
   - Parameter count (total vs trainable)
   - Model size on disk (MB)

   Inference Efficiency:
   - Inference time per sample
   - Batch inference throughput
   - Latency percentiles (p50, p95, p99)

   Resource Utilization:
   - CPU usage percentage
   - GPU utilization (if available)
   - Memory footprint

2. Methods:
   - measure_training_efficiency(model, train_loader)
   - measure_inference_efficiency(model, test_loader)
   - compare_model_sizes()
   - profile_model_complexity()
   - generate_efficiency_report()

3. Compare LoRA vs baseline models:
   - Parameter reduction percentage
   - Training time speedup
   - Memory savings

4. Use psutil for system monitoring
5. Save results to results/metrics/efficiency_metrics.csv

Include visualization comparing efficiency across models.
```

#### Prompt 14: Model Comparison Script
```
Create comprehensive evaluation script in scripts/evaluate_models.py:

1. Load all trained models:
   - Logistic Regression
   - Random Forest
   - XGBoost
   - LoRA model

2. Load test dataset

3. For each model, calculate:
   - Performance metrics (accuracy, AUC-ROC, F1, etc.)
   - Fairness metrics (demographic parity, equalized odds)
   - Efficiency metrics (inference time, model size)

4. Generate comparison tables:
   - Performance comparison table
   - Fairness comparison table
   - Efficiency comparison table

5. Create visualizations:
   - ROC curves for all models on same plot
   - Precision-Recall curves comparison
   - Fairness metrics radar chart
   - Efficiency bar charts

6. Generate comprehensive comparison report (Markdown/HTML):
   - Executive summary
   - Detailed metrics tables
   - Visualizations
   - Recommendations

7. Save everything to results/reports/model_comparison_report.html

Command-line arguments:
- --models-dir
- --test-data-path
- --output-dir

Make it executable as: python scripts/evaluate_models.py
```

### Phase 6: API & Dashboard

#### Prompt 15: FastAPI Backend
```
Create a FastAPI application in src/api/main.py:

1. API endpoints:

   POST /predict
   - Input: JSON with customer features
   - Output: Credit score (0-1000), default probability, risk category (low/medium/high)

   POST /batch-predict
   - Input: List of customer records
   - Output: List of predictions

   GET /models
   - Output: List of available models with metadata

   POST /compare-models
   - Input: Customer features
   - Output: Predictions from all models for comparison

   GET /health
   - Health check endpoint

2. Request/Response schemas using Pydantic in src/api/schemas.py:
   - CustomerFeatures
   - PredictionResponse
   - BatchPredictionRequest
   - ModelInfo

3. Model loading:
   - Load all trained models at startup
   - Support model versioning
   - Cache predictions

4. Include:
   - Input validation
   - Error handling
   - Request logging
   - CORS middleware
   - API documentation (Swagger/OpenAPI)

5. Add authentication (optional):
   - API key validation
   - Rate limiting

Run with: uvicorn src.api.main:app --reload
```

#### Prompt 16: Streamlit Dashboard
```
Create an interactive Streamlit dashboard in streamlit_app/app.py:

1. Pages:

   Page 1: Credit Score Prediction
   - Input form for customer features
   - Select model (Logistic Regression, Random Forest, XGBoost, LoRA)
   - Display prediction with confidence score
   - Show feature importance/contribution
   - Risk category visualization

   Page 2: Model Comparison
   - Upload CSV with customer data
   - Run predictions with all models
   - Side-by-side comparison table
   - Performance metrics comparison
   - Interactive charts

   Page 3: Model Performance
   - Load evaluation results
   - Display performance metrics tables
   - Interactive ROC/PR curves
   - Fairness metrics visualization
   - Efficiency comparison charts

   Page 4: Data Explorer
   - Upload and explore datasets
   - Feature distributions
   - Correlation heatmap
   - Target variable analysis

2. Features:
   - File upload for batch predictions
   - Download predictions as CSV
   - Interactive Plotly charts
   - Model explanation with SHAP values (optional)
   - Responsive layout

3. Styling:
   - Custom theme
   - Professional color scheme
   - Clear navigation

Run with: streamlit run streamlit_app/app.py
```

### Phase 7: Testing & Documentation

#### Prompt 17: Unit Tests
```
Create comprehensive unit tests in tests/:

1. tests/test_data.py:
   - Test synthetic data generation
   - Test feature engineering
   - Test data preprocessing
   - Test data quality checks

2. tests/test_models.py:
   - Test baseline model training
   - Test LoRA model initialization
   - Test model save/load
   - Test prediction outputs

3. tests/test_api.py:
   - Test API endpoints
   - Test request validation
   - Test error handling
   - Test response formats

4. Use pytest framework
5. Include fixtures for test data
6. Mock external dependencies
7. Aim for >80% code coverage

Run with: pytest tests/ -v --cov=src
```

#### Prompt 18: Documentation
```
Create comprehensive documentation:

1. Update README.md with:
   - Project overview and objectives
   - Technology stack
   - Installation instructions
   - Quick start guide
   - Usage examples
   - API documentation
   - Project structure explanation
   - Contributing guidelines
   - License information

2. Create docs/SETUP.md:
   - Detailed setup instructions
   - Environment setup
   - Dependency installation
   - Configuration guide

3. Create docs/USAGE.md:
   - How to generate synthetic data
   - How to train models
   - How to evaluate models
   - How to use the API
   - How to run the dashboard

4. Create docs/ARCHITECTURE.md:
   - System architecture diagram
   - Component descriptions
   - Data flow
   - Model architecture details

5. Add inline documentation:
   - Docstrings for all classes and functions
   - Type hints
   - Code comments for complex logic

6. Create API documentation using Swagger/OpenAPI
```

### Phase 8: Advanced Features (Optional)

#### Prompt 19: Model Explainability
```
Add model explainability using SHAP in src/utils/explainability.py:

1. ExplainabilityAnalyzer class with:
   - SHAP value calculation for all models
   - Feature importance plots
   - Individual prediction explanations
   - Summary plots

2. Methods:
   - explain_prediction(model, features)
   - plot_feature_importance()
   - plot_waterfall(prediction_index)
   - plot_force_plot()
   - generate_explanation_report()

3. Support for:
   - Tree-based models (TreeExplainer)
   - Deep learning models (DeepExplainer)
   - Model-agnostic (KernelExplainer)

4. Integrate with Streamlit dashboard

Use shap library. Save explanations to results/explanations/
```

#### Prompt 20: Hyperparameter Optimization
```
Add automated hyperparameter optimization using Optuna in src/training/hyperparameter_tuning.py:

1. HyperparameterTuner class for each model type:
   - Define search spaces for hyperparameters
   - Use Optuna for Bayesian optimization
   - Track trials and best parameters

2. Optimize:
   - Baseline models (n_estimators, max_depth, learning_rate, etc.)
   - LoRA model (rank, alpha, dropout, learning_rate, batch_size)

3. Methods:
   - define_search_space()
   - objective_function(trial)
   - optimize(n_trials)
   - get_best_params()
   - plot_optimization_history()

4. Save results:
   - Best parameters to configs/
   - Optimization history to results/
   - Visualization plots

Use optuna library. Run with: python scripts/tune_hyperparameters.py
```

---

## README.md Template

Here's the complete README.md for your project:

```markdown
# LoRA-Enhanced Alternative Data Credit Scoring System

A Proof of Concept implementation of Low-Rank Adaptation (LoRA) for credit scoring using alternative data sources in Zimbabwe's financial inclusion context.

## 🎯 Project Overview

This project implements a LoRA-enhanced machine learning system for credit scoring that uses alternative data (mobile money transactions, utility payments, digital commerce) to assess creditworthiness for underserved populations in Zimbabwe.

### Key Features

- **Synthetic Alternative Data Generation**: Simulates Zimbabwean mobile money and alternative data patterns
- **Multiple Model Comparison**: Logistic Regression, Random Forest, XGBoost, and LoRA-enhanced deep learning
- **Comprehensive Evaluation**: Performance, fairness, and efficiency metrics
- **REST API**: FastAPI-based prediction service
- **Interactive Dashboard**: Streamlit web interface for predictions and analysis
- **Fairness Analysis**: Bias detection across demographic groups

## 🏗️ Architecture

```
Data Layer → Preprocessing → Model Training → Evaluation → API/Dashboard
```

### Models Implemented

1. **Baseline Models**
   - Logistic Regression
   - Random Forest
   - XGBoost (Gradient Boosting)

2. **LoRA-Enhanced Model**
   - Transformer-based architecture with LoRA adaptation
   - 90% parameter reduction vs full fine-tuning
   - Efficient training on limited compute

## 📋 Requirements

- Python 3.9+
- PyTorch 2.1+
- CUDA 11.8+ (optional, for GPU acceleration)
- 8GB RAM minimum (16GB recommended)

## 🚀 Quick Start

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/lora-credit-scoring.git
cd lora-credit-scoring
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate Synthetic Data

```bash
python scripts/generate_synthetic_data.py --num-customers 10000 --output data/synthetic/
```

### 5. Train Models

**Train Baseline Models:**
```bash
python scripts/train_baseline.py --data-path data/synthetic/alternative_data.csv --output-dir models/baseline/
```

**Train LoRA Model:**
```bash
python scripts/train_lora.py --data-path data/synthetic/alternative_data.csv --epochs 50 --batch-size 32 --output-dir models/lora/
```

### 6. Evaluate Models

```bash
python scripts/evaluate_models.py --models-dir models/ --test-data-path data/synthetic/test_data.csv --output-dir results/
```

### 7. Run API Server

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

API will be available at: http://localhost:8000  
API docs at: http://localhost:8000/docs

### 8. Launch Dashboard

```bash
streamlit run streamlit_app/app.py
```

Dashboard will open in your browser at: http://localhost:8501

## 📊 Usage Examples

### Predict Credit Score (Python)

```python
from src.models.lora_model import LoRACreditScorer
import torch

# Load trained model
model = LoRACreditScorer.load_pretrained('models/lora/best_model.pt')

# Prepare features
features = {
    'transaction_frequency': 25.5,
    'avg_transaction_amount': 150.0,
    'balance_stability': 0.85,
    'payment_consistency': 0.92,
    # ... other features
}

# Make prediction
with torch.no_grad():
    prediction = model.predict(features)
    
print(f"Default Probability: {prediction['default_prob']:.2%}")
print(f"Credit Score: {prediction['credit_score']}")
print(f"Risk Category: {prediction['risk_category']}")
```

### API Request (cURL)

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST001",
    "transaction_frequency": 25.5,
    "avg_transaction_amount": 150.0,
    "balance_stability": 0.85,
    "payment_consistency": 0.92
  }'
```

### Batch Prediction (Python)

```python
import pandas as pd
import requests

# Load customer data
customers = pd.read_csv('data/customers.csv')

# Make batch prediction
response = requests.post(
    'http://localhost:8000/batch-predict',
    json={'customers': customers.to_dict('records')}
)

predictions = pd.DataFrame(response.json()['predictions'])
predictions.to_csv('results/predictions.csv', index=False)
```

## 📁 Project Structure

```
lora-credit-scoring/
├── data/                   # Data files
├── src/                    # Source code
│   ├── data/              # Data processing
│   ├── models/            # Model implementations
│   ├── training/          # Training logic
│   ├── evaluation/        # Evaluation metrics
│   ├── api/               # FastAPI application
│   └── utils/             # Utilities
├── notebooks/             # Jupyter notebooks
├── scripts/               # Standalone scripts
├── tests/                 # Unit tests
├── configs/               # Configuration files
├── models/                # Saved models
├── results/               # Results and outputs
└── streamlit_app/         # Streamlit dashboard
```

## 🧪 Testing

Run unit tests:

```bash
pytest tests/ -v --cov=src
```

Run specific test file:

```bash
pytest tests/test_models.py -v
```

## 📈 Results

### Model Performance (Sample)

| Model | AUC-ROC | F1-Score | Precision | Recall | Training Time |
|-------|---------|----------|-----------|--------|---------------|
| Logistic Regression | 0.78 | 0.72 | 0.75 | 0.69 | 2.3s |
| Random Forest | 0.84 | 0.79 | 0.82 | 0.76 | 45.2s |
| XGBoost | 0.87 | 0.82 | 0.84 | 0.80 | 38.7s |
| **LoRA Model** | **0.89** | **0.85** | **0.87** | **0.83** | **52.1s** |

### Fairness Metrics (Sample)

| Model | Demographic Parity | Equal Opportunity | Disparate Impact |
|-------|-------------------|-------------------|------------------|
| Logistic Regression | 0.12 | 0.15 | 0.78 |
| Random Forest | 0.09 | 0.11 | 0.82 |
| XGBoost | 0.08 | 0.10 | 0.84 |
| **LoRA Model** | **0.06** | **0.07** | **0.88** |

### Efficiency Metrics (Sample)

| Model | Parameters | Model Size | Inference Time (ms) |
|-------|-----------|------------|---------------------|
| Logistic Regression | 1.2K | 12 KB | 0.8 |
| Random Forest | 5.2M | 42 MB | 5.2 |
| XGBoost | 3.8M | 31 MB | 3.5 |
| **LoRA Model** | **2.1M (8% trainable)** | **18 MB** | **4.1** |

## 🔧 Configuration

Edit configuration files in `configs/`:

**model_config.yaml**
```yaml
lora:
  rank: 8
  alpha: 16
  dropout: 0.1
  target_modules: ["q_lin", "v_lin"]
  
baseline:
  xgboost:
    n_estimators: 100
    max_depth: 6
    learning_rate: 0.1
```

**training_config.yaml**
```yaml
epochs: 50
batch_size: 32
learning_rate: 0.0001
optimizer: adamw
scheduler: cosine
early_stopping_patience: 10
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Pupurayi Paula Marisa** - H240799Q - Harare Institute of Technology
- **Supervisor:** Eng A. Ndlovu

## 🙏 Acknowledgments

- Harare Institute of Technology
- Hugging Face PEFT Library
- Zimbabwe Reserve Bank for policy context
- FinScope Zimbabwe for statistics

## 📚 References

1. Hu, E. J., et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models"
2. Agarwal, S., et al. (2019). "Machine Learning for Credit Risk"
3. Government of Zimbabwe (2021). "National Development Strategy 1"

## 📧 Contact

For questions or collaboration:
- Email: pmarisa@hit.ac.zw
- GitHub: [@yourusername](https://github.com/yourusername)

## 🔗 Links

- [Documentation](docs/)
- [API Documentation](http://localhost:8000/docs)
- [Dashboard](http://localhost:8501)
- [Project Report](results/reports/)
```

---

## Sample Code Snippets

### 1. Synthetic Data Generator (Core Logic)

```python
# src/data/generator.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class AlternativeDataGenerator:
    def __init__(self, num_customers=10000, random_state=42):
        self.num_customers = num_customers
        self.rng = np.random.RandomState(random_state)
        
    def generate_customer_profiles(self):
        """Generate customer demographic profiles"""
        profiles = {
            'customer_id': [f'CUST{i:06d}' for i in range(self.num_customers)],
            'age': self.rng.randint(18, 65, self.num_customers),
            'gender': self.rng.choice(['Male', 'Female'], self.num_customers),
            'location': self.rng.choice(
                ['Harare', 'Bulawayo', 'Chitungwiza', 'Mutare', 'Gweru'],
                self.num_customers,
                p=[0.35, 0.20, 0.15, 0.15, 0.15]
            ),
            'employment_type': self.rng.choice(
                ['Formal', 'Informal', 'Self-Employed'],
                self.num_customers,
                p=[0.30, 0.50, 0.20]
            ),
            'mobile_money_provider': self.rng.choice(
                ['EcoCash', 'OneMoney', 'Innbucks'],
                self.num_customers,
                p=[0.70, 0.20, 0.10]
            )
        }
        return pd.DataFrame(profiles)
    
    def generate_transactions(self, customer_profile, months=6):
        """Generate transaction history for a customer"""
        # Determine if customer is good or bad borrower
        default_prob = self._calculate_default_probability(customer_profile)
        is_defaulter = self.rng.random() < default_prob
        
        transactions = []
        start_date = datetime.now() - timedelta(days=months*30)
        
        if is_defaulter:
            # Irregular patterns for defaulters
            num_transactions = self.rng.randint(10, 50)
            amounts = self.rng.exponential(50, num_transactions)
        else:
            # Regular patterns for good borrowers
            num_transactions = self.rng.randint(50, 150)
            amounts = self.rng.normal(100, 30, num_transactions)
            amounts = np.clip(amounts, 10, 500)
        
        for i in range(num_transactions):
            days_offset = self.rng.randint(0, months*30)
            transaction_date = start_date + timedelta(days=days_offset)
            
            transactions.append({
                'customer_id': customer_profile['customer_id'],
                'transaction_date': transaction_date,
                'transaction_amount': amounts[i],
                'transaction_type': self.rng.choice(
                    ['Transfer', 'Payment', 'Withdrawal', 'Airtime'],
                    p=[0.40, 0.30, 0.20, 0.10]
                ),
                'merchant_category': self.rng.choice(
                    ['Retail', 'Utility', 'Transport', 'Food', 'Other'],
                    p=[0.30, 0.25, 0.20, 0.15, 0.10]
                )
            })
        
        return pd.DataFrame(transactions), int(is_defaulter)
    
    def _calculate_default_probability(self, profile):
        """Calculate default probability based on profile"""
        base_prob = 0.20
        
        # Age factor
        if profile['age'] < 25:
            base_prob += 0.10
        elif profile['age'] > 50:
            base_prob += 0.05
        
        # Employment factor
        if profile['employment_type'] == 'Informal':
            base_prob += 0.15
        elif profile['employment_type'] == 'Self-Employed':
            base_prob += 0.08
        
        return min(base_prob, 0.50)
    
    def generate_dataset(self):
        """Generate complete dataset"""
        profiles = self.generate_customer_profiles()
        
        all_transactions = []
        targets = []
        
        for idx, profile in profiles.iterrows():
            transactions, default = self.generate_transactions(profile)
            all_transactions.append(transactions)
            targets.append(default)
        
        # Combine all transactions
        transactions_df = pd.concat(all_transactions, ignore_index=True)
        
        # Create target dataframe
        targets_df = profiles[['customer_id']].copy()
        targets_df['default'] = targets
        
        return transactions_df, targets_df

# Usage
generator = AlternativeDataGenerator(num_customers=10000)
transactions, targets = generator.generate_dataset()
```

### 2. LoRA Model Implementation

```python
# src/models/lora_model.py
import torch
import torch.nn as nn
from transformers import AutoModel
from peft import LoraConfig, get_peft_model, TaskType

class LoRACreditScorer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Feature embeddings
        self.numerical_projection = nn.Linear(
            config['num_numerical_features'],
            config['hidden_dim']
        )
        
        # Base transformer model
        self.base_model = AutoModel.from_pretrained(
            config['base_model_name']
        )
        
        # Apply LoRA
        lora_config = LoraConfig(
            r=config['lora_rank'],
            lora_alpha=config['lora_alpha'],
            lora_dropout=config['lora_dropout'],
            target_modules=config['lora_target_modules'],
            bias="none",
            task_type=TaskType.SEQ_CLS
        )
        
        self.model = get_peft_model(self.base_model, lora_config)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(config['hidden_dim'], config['hidden_dim'] // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config['hidden_dim'] // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, numerical_features):
        # Project numerical features
        x = self.numerical_projection(numerical_features)
        
        # Add batch and sequence dimensions for transformer
        x = x.unsqueeze(1)  # [batch, 1, hidden_dim]
        
        # Pass through LoRA-adapted transformer
        outputs = self.model(inputs_embeds=x)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # Classification
        logits = self.classifier(pooled_output)
        
        return logits
    
    def count_parameters(self):
        """Count trainable vs total parameters"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'trainable_percentage': (trainable_params / total_params) * 100
        }
    
    @classmethod
    def load_pretrained(cls, path):
        """Load pretrained model"""
        checkpoint = torch.load(path)
        config = checkpoint['config']
        model = cls(config)
        model.load_state_dict(checkpoint['model_state_dict'])
        return model
```

### 3. FastAPI Endpoint

```python
# src/api/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import numpy as np
from src.models.lora_model import LoRACreditScorer

app = FastAPI(title="LoRA Credit Scoring API")

# Load models at startup
models = {}

@app.on_event("startup")
async def load_models():
    models['lora'] = LoRACreditScorer.load_pretrained('models/lora/best_model.pt')
    models['lora'].eval()

class CustomerFeatures(BaseModel):
    customer_id: str
    transaction_frequency: float
    avg_transaction_amount: float
    balance_stability: float
    payment_consistency: float
    # Add more features...

class PredictionResponse(BaseModel):
    customer_id: str
    default_probability: float
    credit_score: int
    risk_category: str

@app.post("/predict", response_model=PredictionResponse)
async def predict(features: CustomerFeatures):
    try:
        # Prepare features
        feature_array = np.array([
            features.transaction_frequency,
            features.avg_transaction_amount,
            features.balance_stability,
            features.payment_consistency
        ])
        
        # Make prediction
        with torch.no_grad():
            feature_tensor = torch.FloatTensor(feature_array).unsqueeze(0)
            prediction = models['lora'](feature_tensor)
            default_prob = prediction.item()
        
        # Convert to credit score (300-850 range)
        credit_score = int(850 - (default_prob * 550))
        
        # Determine risk category
        if default_prob < 0.20:
            risk_category = "Low"
        elif default_prob < 0.50:
            risk_category = "Medium"
        else:
            risk_category = "High"
        
        return PredictionResponse(
            customer_id=features.customer_id,
            default_probability=default_prob,
            credit_score=credit_score,
            risk_category=risk_category
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "models_loaded": list(models.keys())}
```

---

## Testing Strategy

### 1. Data Testing
- Validate synthetic data distributions
- Check for data leakage
- Verify feature engineering correctness

### 2. Model Testing
- Test model initialization
- Test forward pass
- Test save/load functionality
- Verify output shapes and ranges

### 3. API Testing
- Test all endpoints
- Validate request/response schemas
- Test error handling
- Load testing

### 4. Integration Testing
- End-to-end pipeline testing
- Test data flow through all components

---

## Deployment Considerations

### Local Deployment
```bash
# Using Docker
docker build -t lora-credit-scoring .
docker run -p 8000:8000 lora-credit-scoring
```

### Cloud Deployment Options
1. **AWS**: EC2 + S3 for models
2. **Google Cloud**: Cloud Run + Cloud Storage
3. **Azure**: App Service + Blob Storage
4. **Heroku**: For quick prototyping

### Production Checklist
- [ ] Model versioning
- [ ] API authentication
- [ ] Rate limiting
- [ ] Logging and monitoring
- [ ] Model retraining pipeline
- [ ] A/B testing framework
- [ ] Data drift detection

---

## Next Steps After PoC

1. **Data Collection**: Partner with real mobile money providers
2. **Model Refinement**: Fine-tune on real data
3. **Regulatory Approval**: Comply with RBZ requirements
4. **Pilot Testing**: Test with selected MFIs
5. **Scale**: Deploy to production

---

This guide provides everything you need to build a complete PoC. Start with Phase 1 prompts and work sequentially through all phases. Each prompt is designed to be copy-pasted directly into Cursor AI for implementation.
