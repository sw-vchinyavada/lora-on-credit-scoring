#!/usr/bin/env python3
"""
Generate or download data for LoRA Credit Scoring.

Usage:
  python scripts/generate_data.py --dataset german_credit
  python scripts/generate_data.py --dataset zimbabwe --num-customers 5000
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_german_credit, AlternativeDataGenerator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="german_credit", choices=["german_credit", "zimbabwe"])
    ap.add_argument("--num-customers", type=int, default=5000)
    ap.add_argument("--output-dir", default="data/synthetic")
    args = ap.parse_args()
    
    if args.dataset == "german_credit":
        print("Loading German Credit Dataset (UCI)...")
        df = load_german_credit()
        out_dir = Path("data/raw")
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "german_credit.csv"
        df.to_csv(path, index=False)
        print(f"Saved {len(df)} rows to {path}")
    else:
        print("Generating Zimbabwean synthetic data...")
        gen = AlternativeDataGenerator(num_customers=args.num_customers)
        gen.save_dataset(output_dir=args.output_dir, base_name="zimbabwe_alternative")
        print("Done.")


if __name__ == "__main__":
    main()
