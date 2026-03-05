"""
Synthetic Alternative Data Generator - Zimbabwean Mobile Money Simulation.

Simulates EcoCash, OneMoney, Innbucks transaction patterns for credit scoring
research when real data is unavailable.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple


class AlternativeDataGenerator:
    """
    Generates synthetic Zimbabwean mobile money and alternative data
    for credit scoring experiments.
    """
    
    PROVIDERS = ["EcoCash", "OneMoney", "Innbucks"]
    LOCATIONS = ["Harare", "Bulawayo", "Chitungwiza", "Mutare", "Gweru", "Kadoma", "Masvingo"]
    EMPLOYMENT = ["Formal", "Informal", "Self-Employed", "Unemployed"]
    TX_TYPES = ["Transfer", "Payment", "Withdrawal", "Airtime", "Bill Pay"]
    MERCHANT_CATEGORIES = ["Retail", "Utility", "Transport", "Food", "Education", "Other"]
    
    def __init__(
        self,
        num_customers: int = 5000,
        months_history: int = 6,
        random_state: int = 42
    ):
        self.num_customers = num_customers
        self.months_history = months_history
        self.rng = np.random.RandomState(random_state)
    
    def _default_probability(self, age: int, employment: str, location: str) -> float:
        """Base default probability from demographics."""
        p = 0.20
        if age < 25: p += 0.12
        elif age > 50: p += 0.05
        if employment == "Informal": p += 0.15
        elif employment == "Unemployed": p += 0.25
        elif employment == "Self-Employed": p += 0.08
        if location in ["Harare", "Bulawayo"]: p -= 0.05  # Urban
        return min(p, 0.55)
    
    def generate(self) -> pd.DataFrame:
        """Generate complete synthetic dataset with aggregated features."""
        start_date = datetime.now() - timedelta(days=self.months_history * 30)
        records = []
        
        for i in range(self.num_customers):
            age = int(self.rng.randint(18, 65))
            gender = self.rng.choice(["Male", "Female"])
            location = self.rng.choice(self.LOCATIONS, p=[0.35, 0.20, 0.12, 0.10, 0.08, 0.08, 0.07])
            employment = self.rng.choice(self.EMPLOYMENT, p=[0.30, 0.45, 0.15, 0.10])
            provider = self.rng.choice(self.PROVIDERS, p=[0.70, 0.22, 0.08])
            
            default_prob = self._default_probability(age, employment, location)
            is_default = self.rng.random() < default_prob
            
            # Transaction behavior
            if is_default:
                n_tx = self.rng.randint(8, 40)
                avg_amount = self.rng.uniform(20, 80)
                freq = self.rng.uniform(0.1, 0.5)  # transactions per day
                consistency = self.rng.uniform(0.2, 0.5)
            else:
                n_tx = self.rng.randint(40, 150)
                avg_amount = self.rng.uniform(80, 250)
                freq = self.rng.uniform(0.5, 2.0)
                consistency = self.rng.uniform(0.7, 0.98)
            
            # Add noise
            total_volume = n_tx * avg_amount * self.rng.uniform(0.8, 1.2)
            days_since_last = self.rng.randint(1, 30) if is_default else self.rng.randint(1, 7)
            balance_stability = max(0, consistency + self.rng.normal(0, 0.1))
            airtime_regularity = self.rng.uniform(0.3, 0.95)
            utility_timeliness = max(0.2, consistency + self.rng.normal(0, 0.15))
            merchant_diversity = self.rng.randint(3, 15)
            
            records.append({
                "customer_id": f"CUST{i:06d}",
                "age": age,
                "gender": gender,
                "location": location,
                "employment_type": employment,
                "mobile_money_provider": provider,
                "transaction_frequency": freq,
                "avg_transaction_amount": round(avg_amount, 2),
                "total_volume": round(total_volume, 2),
                "days_since_last_transaction": days_since_last,
                "balance_stability": round(min(1, max(0, balance_stability)), 4),
                "payment_consistency": round(min(1, max(0, consistency + self.rng.normal(0, 0.08))), 4),
                "airtime_regularity": round(min(1, airtime_regularity), 4),
                "utility_timeliness": round(min(1, utility_timeliness), 4),
                "merchant_diversity": merchant_diversity,
                "num_transactions": n_tx,
                "default": int(is_default)
            })
        
        return pd.DataFrame(records)
    
    def save_dataset(
        self,
        output_dir: str = "data/synthetic",
        base_name: str = "zimbabwe_alternative"
    ) -> Tuple[Path, Path, Path]:
        """Generate and save train/test splits."""
        df = self.generate()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 80-20 stratified split
        from sklearn.model_selection import train_test_split
        train_df, test_df = train_test_split(
            df, test_size=0.2, stratify=df["default"], random_state=42
        )
        
        full_path = output_dir / f"{base_name}_data.csv"
        train_path = output_dir / f"{base_name}_train.csv"
        test_path = output_dir / f"{base_name}_test.csv"
        
        df.to_csv(full_path, index=False)
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        print(f"Generated {len(df)} records. Train: {len(train_df)}, Test: {len(test_df)}")
        return full_path, train_path, test_path
