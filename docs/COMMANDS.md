# Command Reference — All Run Commands

Quick lookup for every command in the project.

---

## Setup Commands

### Virtual environment (venv)

| Command | What it does |
|---------|--------------|
| `python3 -m venv venv` | Create virtual environment (use python3) |
| `source venv/bin/activate` | Activate venv (Linux/Mac) |
| `venv\Scripts\activate` | Activate venv (Windows) |
| `deactivate` | Leave the virtual environment |

### Dependencies

| Command | What it does |
|---------|--------------|
| `pip install -r requirements.txt` | Install all dependencies (run with venv active) |
| `python3 -m pip install -r requirements.txt` | Install using python3 explicitly |

---

## Data Commands

| Command | What it does |
|---------|--------------|
| `python3 scripts/generate_data.py --dataset german_credit` | Download German Credit from UCI |
| `python3 scripts/generate_data.py --dataset zimbabwe --num-customers 5000` | Generate Zimbabwe synthetic data (5000 customers) |

**Output locations:**
- German Credit → `data/raw/german_credit.csv` (if you run the CSV export script) or `data/raw/german.data-numeric`
- Zimbabwe synthetic → `data/synthetic/zimbabwe_alternative_data.csv`, `_train.csv`, `_test.csv`

---

## Training Commands

| Command | What it does |
|---------|--------------|
| `python3 scripts/train_all.py --data-path german_credit` | Train all models using German Credit |
| `python3 scripts/train_all.py --data-path data/synthetic/zimbabwe_alternative_train.csv` | Train using Zimbabwe synthetic data |
| `python3 scripts/train_all.py --data-path german_credit --epochs 10` | Train with fewer epochs (faster) |
| `python3 scripts/train_all.py --data-path german_credit --epochs 30` | Train with more epochs (may improve results) |
| `python3 scripts/train_all.py --data-path german_credit --batch-size 16` | Use smaller batch size (if memory issues) |
| `python3 scripts/train_all.py --data-path german_credit --device cuda` | Use GPU (if available) |

**Output locations:**
- Models → `models/baseline/*.pkl`, `models/lora/best_model.pt`
- Preprocessor → `models/preprocessor.pkl`
- Results → `results/metrics/training_results.json`

---

## Dashboard & API Commands

| Command | What it does |
|---------|--------------|
| `streamlit run streamlit_app/app.py` | Launch Streamlit dashboard (default port 8501) |
| `streamlit run streamlit_app/app.py --server.port 8502` | Launch on different port |
| `streamlit run streamlit_app/app.py --server.headless true` | Run without auto-opening browser |

**Access:** http://localhost:8501

---

## Command-Line Options (Full List)

### `generate_data.py`

```
--dataset       Choices: german_credit | zimbabwe   (default: german_credit)
--num-customers Number of synthetic customers      (default: 5000, for zimbabwe only)
--output-dir    Where to save data                  (default: data/synthetic)
```

### `train_all.py`

```
--data-path    Path to data file or "german_credit"  (default: german_credit)
--output-dir  Where to save models                 (default: models)
--epochs      Training epochs for LoRA             (default: 15)
--batch-size  Batch size                           (default: 32)
--device      cpu or cuda                          (default: cpu)
```

---

## Typical Workflow

**First time (full run):**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 scripts/generate_data.py --dataset german_credit
python3 scripts/train_all.py --data-path german_credit
streamlit run streamlit_app/app.py
```

**After training (only dashboard):**
```bash
source venv/bin/activate
streamlit run streamlit_app/app.py
```

**Re-train with different settings:**
```bash
python3 scripts/train_all.py --data-path german_credit --epochs 20 --device cuda
```
