#!/usr/bin/env python3
"""
Train all models: Baselines + LoRA.

Single script to run the full training pipeline for dissertation demo.
Usage:
  python scripts/train_all.py --data-path data/raw/german_credit.csv
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from src.data import load_dataset, DataPreprocessor
from src.models import LogisticRegressionModel, RandomForestModel, GradientBoostingModel, LoRACreditScorer
from src.training import LoRATrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default="german_credit")
    ap.add_argument("--output-dir", default="models")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline").mkdir(exist_ok=True)
    (out_dir / "lora").mkdir(exist_ok=True)
    
    print("=" * 60)
    print("LoRA Credit Scoring - Full Training Pipeline")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading data...")
    df = load_dataset(args.data_path)
    if "default" not in df.columns and "class" in df.columns:
        df["default"] = (df["class"] == 2).astype(int)
    print(f"   Dataset: {len(df)} samples, {df['default'].sum()} defaults")
    
    # Preprocess
    print("\n2. Preprocessing...")
    prep = DataPreprocessor(target="default", test_size=0.2)
    X, y, _ = prep.fit_transform(df)
    X_train, X_test, y_train, y_test = prep.split(X, y)
    
    # Pad/crop features for LoRA (expects 24)
    n_feat = X_train.shape[1]
    if n_feat < 24:
        X_train = np.pad(X_train, ((0, 0), (0, 24 - n_feat)), mode='constant', constant_values=0)
        X_test = np.pad(X_test, ((0, 0), (0, 24 - n_feat)), mode='constant', constant_values=0)
    elif n_feat > 24:
        X_train = X_train[:, :24]
        X_test = X_test[:, :24]
    n_feat = X_train.shape[1]
    
    # Split val from train for LoRA
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)
    
    prep.save(str(out_dir / "preprocessor.pkl"))
    
    results = {}
    
    # 3. Train baselines
    print("\n3. Training baseline models...")
    baselines = [
        ("logistic_regression", LogisticRegressionModel()),
        ("random_forest", RandomForestModel()),
        ("gradient_boosting", GradientBoostingModel()),
    ]
    
    for name, model in baselines:
        print(f"   Training {name}...")
        model.train(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)
        model.save_model(str(out_dir / "baseline" / f"{name}.pkl"))
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "f1": float(f1_score(y_test, pred)),
            "auc_roc": float(roc_auc_score(y_test, proba)),
        }
    
    # 4. Train LoRA
    print("\n4. Training LoRA model...")
    lora = LoRACreditScorer(num_features=n_feat, hidden_dim=768)
    params = lora.count_parameters()
    print(f"   Total params: {params['total']:,} | Trainable: {params['trainable']:,} ({params['trainable_pct']:.1f}%)")
    
    trainer = LoRATrainer(lora, learning_rate=2e-5, device=args.device, patience=5)
    trainer.fit(X_tr, y_tr, X_val, y_val, epochs=args.epochs, batch_size=args.batch_size)
    
    lora.save_pretrained(str(out_dir / "lora" / "best_model.pt"))
    
    proba_lora = lora.predict_proba_numpy(X_test, args.device)
    pred_lora = (proba_lora > 0.5).astype(int)
    results["lora"] = {
        "accuracy": float(accuracy_score(y_test, pred_lora)),
        "f1": float(f1_score(y_test, pred_lora)),
        "auc_roc": float(roc_auc_score(y_test, proba_lora)),
        "trainable_params": params["trainable"],
        "total_params": params["total"],
    }
    
    # Save results
    results_path = Path("results/metrics")
    results_path.mkdir(parents=True, exist_ok=True)
    with open(results_path / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for name, m in results.items():
        print(f"  {name:20s} | AUC: {m['auc_roc']:.3f} | F1: {m['f1']:.3f} | Acc: {m.get('accuracy', 0):.3f}")
    print("\nModels saved to", out_dir)
    print("Done.")


if __name__ == "__main__":
    main()
