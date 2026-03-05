# LoRA-Enhanced Alternative Data Credit Scoring

> **MSc Software Engineering Dissertation**  
> Pupurayi Paula Marisa (H240799Q) | Harare Institute of Technology | Supervisor: Eng A. Ndlovu

A proof-of-concept credit scoring system using **LoRA** (Low-Rank Adaptation) with real data from the UCI ML Repository. Designed for easy presentation to the dissertation panel.

---

## How to Run

### 1. Create and activate virtual environment

```bash
python3 -m venv venv
source venv/bin/activate          # Linux/macOS
# venv\Scripts\activate          # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

```bash
python3 scripts/generate_data.py --dataset german_credit
```

### 4. Train all models

```bash
python3 scripts/train_all.py --data-path german_credit --epochs 15
```

### 5. Launch the dashboard

```bash
streamlit run streamlit_app/app.py
```

Open **http://localhost:8501** in your browser.

---

## Documentation

| Document | Contents |
|----------|----------|
| **[docs/QUICKSTART.md](docs/QUICKSTART.md)** | Step-by-step run guide with prerequisites |
| **[docs/SETUP.md](docs/SETUP.md)** | Virtual environment (venv) setup with python3 |
| **[docs/COMMANDS.md](docs/COMMANDS.md)** | All commands and options |
| **[docs/USAGE.md](docs/USAGE.md)** | How to use the dashboard, models, and results |

---

## What's Included

| Component | Description |
|-----------|-------------|
| **Data** | German Credit (UCI) — real, citable benchmark |
| **Models** | LR, Random Forest, XGBoost + **LoRA (DistilBERT)** |
| **Dashboard** | Streamlit app for panel presentation |
| **Notebook** | `notebooks/00_Dissertation_Demo.ipynb` — walkthrough |

---

## Architecture

```
Data (UCI German Credit) → Preprocess → [LR | RF | XGB | LoRA] → Evaluate
```

**LoRA** uses Hugging Face PEFT with DistilBERT. Tabular features are projected to the transformer embedding space. Only ~8% of parameters are trained (LoRA matrices).

---

## Project Files

```
lora-project/
├── scripts/
│   ├── generate_data.py    # Download dataset or generate synthetic data
│   └── train_all.py        # Train baselines + LoRA
├── src/
│   ├── data/               # Loader, preprocessor
│   ├── models/             # Baseline + LoRA
│   └── training/           # LoRA trainer
├── streamlit_app/app.py    # Presentation dashboard
├── notebooks/00_Dissertation_Demo.ipynb
├── docs/                   # Documentation
│   ├── QUICKSTART.md       # Step-by-step run guide
│   ├── COMMANDS.md         # Command reference
│   └── USAGE.md            # Usage guide
└── configs/                # Model, training, data configs
```

---

## References

- Hu et al. (2021) *LoRA: Low-Rank Adaptation of Large Language Models*
- Hofmann (1994) *Statlog German Credit Data* — UCI
- Hugging Face PEFT: https://github.com/huggingface/peft
