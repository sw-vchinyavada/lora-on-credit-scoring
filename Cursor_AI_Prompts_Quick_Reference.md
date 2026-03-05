# Cursor AI Prompts - Quick Reference Guide

## How to Use This Guide

1. **Work sequentially** through the phases (1-8)
2. **Copy each prompt exactly** into Cursor AI
3. **Wait for completion** before moving to the next prompt
4. **Review the generated code** and test before proceeding
5. **Customize** configuration files as needed for your specific use case

---

## Phase 1: Project Setup (Prompts 1-2)

### Prompt 1: Initialize Project Structure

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

---

### Prompt 2: Create Configuration Management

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

---

## Phase 2: Data Generation & Processing (Prompts 3-5)

### Prompt 3: Synthetic Data Generator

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

---

### Prompt 4: Feature Engineering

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

---

### Prompt 5: Data Preprocessor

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

---

## Phase 3: Baseline Models (Prompts 6-7)

### Prompt 6: Baseline Model Implementation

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

---

### Prompt 7: Training Script for Baselines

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

---

## Phase 4: LoRA Implementation (Prompts 8-10)

### Prompt 8: LoRA Model Architecture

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

---

### Prompt 9: LoRA Training Pipeline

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

---

### Prompt 10: LoRA Training Script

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

---

## Phase 5: Evaluation & Comparison (Prompts 11-14)

### Prompt 11: Performance Metrics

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

---

### Prompt 12: Fairness Metrics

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

---

### Prompt 13: Efficiency Metrics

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

---

### Prompt 14: Model Comparison Script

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

---

## Phase 6: API & Dashboard (Prompts 15-16)

### Prompt 15: FastAPI Backend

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

---

### Prompt 16: Streamlit Dashboard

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

---

## Phase 7: Testing & Documentation (Prompts 17-18)

### Prompt 17: Unit Tests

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

---

### Prompt 18: Documentation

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

---

## Phase 8: Advanced Features (Prompts 19-20) - OPTIONAL

### Prompt 19: Model Explainability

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

---

### Prompt 20: Hyperparameter Optimization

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

## Execution Checklist

Use this checklist to track your progress:

### Phase 1: Setup
- [ ] Prompt 1: Project structure created
- [ ] Prompt 2: Configuration management implemented
- [ ] Verified: All directories and files exist

### Phase 2: Data
- [ ] Prompt 3: Synthetic data generator created
- [ ] Prompt 4: Feature engineering implemented
- [ ] Prompt 5: Data preprocessor implemented
- [ ] Tested: Generated 10,000 customer records successfully

### Phase 3: Baseline Models
- [ ] Prompt 6: Baseline models implemented
- [ ] Prompt 7: Training script created
- [ ] Tested: All three baselines trained successfully

### Phase 4: LoRA
- [ ] Prompt 8: LoRA model architecture implemented
- [ ] Prompt 9: Training pipeline created
- [ ] Prompt 10: Training script created
- [ ] Tested: LoRA model trains and saves checkpoints

### Phase 5: Evaluation
- [ ] Prompt 11: Performance metrics implemented
- [ ] Prompt 12: Fairness metrics implemented
- [ ] Prompt 13: Efficiency metrics implemented
- [ ] Prompt 14: Comparison script created
- [ ] Tested: All models evaluated and compared

### Phase 6: API & Dashboard
- [ ] Prompt 15: FastAPI backend created
- [ ] Prompt 16: Streamlit dashboard created
- [ ] Tested: API responds to requests
- [ ] Tested: Dashboard displays predictions

### Phase 7: Testing & Docs
- [ ] Prompt 17: Unit tests created
- [ ] Prompt 18: Documentation completed
- [ ] Tested: All tests pass with >80% coverage

### Phase 8: Advanced (Optional)
- [ ] Prompt 19: SHAP explainability added
- [ ] Prompt 20: Hyperparameter tuning added

---

## Tips for Success

1. **Test After Each Prompt**: Don't move to the next prompt until current code works
2. **Read Generated Code**: Understand what Cursor AI creates before proceeding
3. **Customize Configs**: Adjust YAML configs to match your specific needs
4. **Start Small**: Test with 1,000 customers before scaling to 10,000
5. **Use GPU**: If available, training will be much faster
6. **Save Checkpoints**: Always save model checkpoints during training
7. **Version Control**: Commit after each working phase
8. **Document Changes**: Note any modifications you make to generated code

---

## Common Customizations

### Adjust Dataset Size
In Prompt 3, change:
```python
--num-customers 10000  # Change to 1000 for quick testing
```

### Reduce Training Time
In Prompt 10, change:
```bash
--epochs 50  # Change to 10 for quick testing
--batch-size 32  # Increase to 64 for faster training (if GPU memory allows)
```

### Change LoRA Parameters
In `configs/model_config.yaml`:
```yaml
lora:
  rank: 8  # Try 4, 8, 16, 32
  alpha: 16  # Typically 2x rank
  dropout: 0.1  # Try 0.05, 0.1, 0.2
```

---

## Getting Help

If you encounter issues:

1. **Check Error Messages**: Read the full error trace
2. **Google the Error**: Most errors have solutions online
3. **Check Dependencies**: Ensure all packages are installed correctly
4. **Ask Cursor AI**: Paste the error and ask for help
5. **Consult Documentation**: Check official library docs
6. **Contact Supervisor**: Eng A. Ndlovu for academic guidance

---

**Ready to Start?** Begin with Prompt 1 and work your way through!

Good luck with your PoC implementation! 🚀
