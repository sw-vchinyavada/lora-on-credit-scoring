"""
Data Loader - Real and synthetic credit datasets.

Uses the German Credit Dataset from UCI ML Repository (real, citable) and
supports synthetic Zimbabwean alternative data.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


# German Credit column names (german.data-numeric format)
GERMAN_CREDIT_COLUMNS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_rate", "personal_status",
    "other_parties", "residence_since", "property_magnitude", "age",
    "other_installment_plans", "housing", "existing_credits", "job",
    "num_dependents", "own_telephone", "foreign_worker", "class"
]


def load_german_credit(
    data_dir: Optional[str] = None,
    url: str = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
) -> pd.DataFrame:
    """
    Load the German Credit Dataset from UCI ML Repository.
    
    The Statlog German Credit Data is a well-known benchmark for credit scoring
    (Hofmann, 1994). 1000 instances, 20 features, binary classification.
    
    Returns:
        DataFrame with columns and target 'class' (1=good, 2=bad)
    """
    data_dir = Path(data_dir or "data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    numeric_path = data_dir / "german.data-numeric"
    
    if not numeric_path.exists():
        import urllib.request
        import zipfile
        import shutil
        zip_path = data_dir / "german_credit.zip"
        print("Downloading German Credit from UCI...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(data_dir)
        for f in data_dir.rglob("*"):
            if f.is_file() and "german.data-numeric" in f.name and f.resolve() != numeric_path.resolve():
                shutil.copy(f, numeric_path)
                break
        if not numeric_path.exists():
            for f in data_dir.rglob("*numeric*"):
                if f.is_file() and f.suffix != ".zip" and f.resolve() != numeric_path.resolve():
                    shutil.copy(f, numeric_path)
                    break
        if zip_path.exists():
            zip_path.unlink(missing_ok=True)
    
    # Load - format is space-separated, no header
    df = pd.read_csv(numeric_path, sep=r'\s+', header=None)
    
    # german.data-numeric: 24 cols (20+4 indicator), last=class
    n_cols = df.shape[1]
    col_names = [f"attr_{i}" for i in range(n_cols - 1)] + ["class"]
    
    df.columns = col_names
    
    # Standardize: 1=good (0), 2=bad (1) for binary classification
    df["default"] = (df["class"] == 2).astype(int)
    
    return df


def load_dataset(
    source: str = "german_credit",
    data_dir: Optional[str] = None
) -> pd.DataFrame:
    """
    Load dataset by name.
    
    Args:
        source: "german_credit" (UCI) or path to CSV
        data_dir: Base data directory
        
    Returns:
        DataFrame with features and 'default' target (0/1)
    """
    if source == "german_credit":
        return load_german_credit(data_dir)
    
    # Assume file path
    path = Path(source)
    if path.exists():
        return pd.read_csv(path)
    
    raise FileNotFoundError(f"Dataset not found: {source}")
