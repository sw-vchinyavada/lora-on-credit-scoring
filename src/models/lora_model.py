"""
LoRA-Enhanced Credit Scorer using Hugging Face PEFT.

Uses DistilBERT as base model with LoRA adaptation for parameter-efficient
credit scoring. Tabular features are projected to transformer embedding space.
Reference: Hu et al. (2021) "LoRA: Low-Rank Adaptation of Large Language Models"
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from transformers import AutoModelForSequenceClassification, AutoConfig
from peft import LoraConfig, get_peft_model, TaskType


class LoRACreditScorer(nn.Module):
    """
    LoRA-adapted Transformer for credit scoring.
    Projects tabular features to BERT embedding dim, then uses LoRA fine-tuning.
    """
    
    def __init__(
        self,
        num_features: int = 24,
        hidden_dim: int = 768,
        base_model_name: str = "distilbert-base-uncased",
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        
        # Project tabular features to BERT embedding dimension
        self.feature_projection = nn.Sequential(
            nn.Linear(num_features, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        # Load base model - binary classification
        config = AutoConfig.from_pretrained(base_model_name, num_labels=2)
        self.base_model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name, config=config
        )
        
        # Apply LoRA to attention layers
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_lin", "v_lin"],  # DistilBERT uses q_lin, v_lin
            bias="none",
            task_type=TaskType.SEQ_CLS
        )
        
        self.model = get_peft_model(self.base_model, lora_config)
        self.base_model_name = base_model_name
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, num_features] - tabular features
        Returns: [batch, 2] logits
        """
        batch_size = x.size(0)
        # Project to embedding: [batch, hidden_dim]
        emb = self.feature_projection(x)
        # BERT expects [batch, seq_len, hidden_dim] - use 1 token
        inputs_embeds = emb.unsqueeze(1)
        # Dummy attention mask (all 1s)
        attention_mask = torch.ones(batch_size, 1, dtype=torch.long, device=x.device)
        
        outputs = self.model(
            input_ids=None, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        return outputs.logits
    
    def predict_proba_numpy(self, X: np.ndarray, device: str = "cpu") -> np.ndarray:
        """Numpy interface for predictions."""
        self.eval()
        with torch.no_grad():
            x = torch.FloatTensor(X).to(device)
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)[:, 1]
            return probs.cpu().numpy()
    
    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "trainable_pct": 100 * trainable / total if total > 0 else 0
        }
    
    def save_pretrained(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.state_dict(),
            "num_features": self.num_features,
            "hidden_dim": self.hidden_dim,
        }, path)
    
    @classmethod
    def load_pretrained(cls, path: str, device: str = "cpu") -> "LoRACreditScorer":
        ckpt = torch.load(path, map_location=device)
        model = cls(num_features=ckpt["num_features"], hidden_dim=ckpt["hidden_dim"])
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model
