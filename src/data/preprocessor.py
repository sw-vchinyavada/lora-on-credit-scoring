"""
Data Preprocessor - Cleaning, encoding, scaling, and splitting.
"""

import pickle
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer


class DataPreprocessor:
    """
    Preprocessing pipeline for credit scoring data.
    """
    
    def __init__(
        self,
        numerical_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
        target: str = "default",
        test_size: float = 0.2,
        random_state: int = 42
    ):
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.target = target
        self.test_size = test_size
        self.random_state = random_state
        
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="median")
        self.label_encoders = {}
        self.feature_columns_ = []
    
    def _infer_features(self, df: pd.DataFrame) -> None:
        """Infer feature columns from dataframe."""
        exclude = [self.target, "customer_id", "class"]
        all_cols = [c for c in df.columns if c not in exclude]
        
        if self.numerical_features is None:
            self.numerical_features = [
                c for c in all_cols
                if df[c].dtype in ["int64", "float64", "int32", "float32"]
            ]
        if self.categorical_features is None:
            self.categorical_features = [
                c for c in all_cols
                if c not in self.numerical_features
            ]
        
        self.feature_columns_ = self.numerical_features + self.categorical_features
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Fit preprocessor and transform data."""
        self._infer_features(df)
        
        X = df[self.feature_columns_].copy()
        y = df[self.target].values if self.target in df.columns else None
        
        # Encode categoricals
        for col in self.categorical_features:
            if col in X.columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str).fillna("missing"))
                self.label_encoders[col] = le
        
        # Fill missing and scale numerical
        X_num = X[self.numerical_features].values
        X_num = self.imputer.fit_transform(X_num)
        X_num = self.scaler.fit_transform(X_num)
        
        X[self.numerical_features] = X_num
        
        # Final feature matrix (numerical only for models)
        X_final = X[self.numerical_features].values.astype(np.float32)
        
        return X_final, y, df
    
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data."""
        X = df[self.feature_columns_].copy()
        
        for col in self.categorical_features:
            if col in X.columns and col in self.label_encoders:
                le = self.label_encoders[col]
                X[col] = X[col].astype(str).fillna("missing")
                unknown = set(X[col]) - set(le.classes_)
                for u in unknown:
                    X.loc[X[col] == u, col] = "missing"
                X[col] = le.transform(X[col])
        
        X_num = X[self.numerical_features].values
        X_num = self.imputer.transform(X_num)
        X_num = self.scaler.transform(X_num)
        
        return X_num.astype(np.float32)
    
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        stratify: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Train-test split."""
        return train_test_split(
            X, y, test_size=self.test_size,
            stratify=y if stratify else None,
            random_state=self.random_state
        )
    
    def save(self, path: str) -> None:
        """Save preprocessor artifacts."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "scaler": self.scaler,
                "imputer": self.imputer,
                "label_encoders": self.label_encoders,
                "numerical_features": self.numerical_features,
                "categorical_features": self.categorical_features,
                "feature_columns_": self.feature_columns_,
                "target": self.target
            }, f)
    
    @classmethod
    def load(cls, path: str) -> "DataPreprocessor":
        """Load preprocessor."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        p = cls()
        for k, v in data.items():
            setattr(p, k, v)
        return p
