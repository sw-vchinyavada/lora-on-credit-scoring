# How to Run — Quick Start Guide

This guide shows exactly what to run to use the LoRA Credit Scoring project.

---

## Prerequisites

- **Python 3.9 or higher**
- **Internet connection** (first run only — to download dataset and model)
- **~2 GB disk space**
- **~10 minutes** for full pipeline (CPU)

---

## Step 1: Open Terminal and Go to Project Folder

```bash
cd /home/vichinyavada/Downloads/paula-dissertaion/lora-project
```

*(Or the path where your `lora-project` folder is.)*

---

## Step 2: Create and Activate Virtual Environment

**Why use venv?** Keeps project dependencies separate from your system Python.

### Create the virtual environment

```bash
python3 -m venv venv
```

This creates a `venv` folder with an isolated Python installation.

### Activate the virtual environment

**Linux / macOS:**
```bash
source venv/bin/activate
```

**Windows (Command Prompt):**
```bash
venv\Scripts\activate
```

**Windows (PowerShell):**
```bash
venv\Scripts\Activate.ps1
```

(On Windows, create venv with `python3 -m venv venv` as well.)

When activated, your prompt will show `(venv)`. All commands below assume the venv is activated.

**To deactivate later:** run `deactivate`

---

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

Wait until installation finishes (about 2–5 minutes).

---

## Step 4: Download the Dataset

```bash
python3 scripts/generate_data.py --dataset german_credit
```

**What it does:** Downloads the German Credit dataset from UCI and saves it in `data/raw/`.

**Output:** `Downloading German Credit from UCI...` and then `Saved 1000 rows to ...`

---

## Step 5: Train All Models

```bash
python3 scripts/train_all.py --data-path german_credit --epochs 15
```

**What it does:**
- Loads the data
- Preprocesses it
- Trains Logistic Regression, Random Forest, XGBoost
- Trains the LoRA model (downloads DistilBERT on first run)
- Saves models in `models/`
- Saves results in `results/metrics/`

**Expected time:** ~5–10 minutes on CPU.

---

## Step 6: Launch the Dashboard

```bash
streamlit run streamlit_app/app.py
```

**What happens:**
- A browser window opens with the dashboard
- If not, open: **http://localhost:8501**

**Use the dashboard for:**
- Overview of the project
- Live predictions
- Model comparison
- Research summary for the panel

---

## All Commands in Order

```bash
cd /home/vichinyavada/Downloads/paula-dissertaion/lora-project

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install, download data, train, run dashboard
pip install -r requirements.txt
python3 scripts/generate_data.py --dataset german_credit
python3 scripts/train_all.py --data-path german_credit --epochs 15
streamlit run streamlit_app/app.py
```

---

## Optional: Run Jupyter Demo

```bash
jupyter notebook notebooks/00_Dissertation_Demo.ipynb
```

Or open the notebook in VS Code / Cursor and run all cells.

---

## Troubleshooting

| Problem | What to do |
|---------|------------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `FileNotFoundError: Dataset not found` | Run Step 4 first: `python3 scripts/generate_data.py --dataset german_credit` |
| Port 8501 already in use | Run: `streamlit run streamlit_app/app.py --server.port 8502` |
| Out of memory during training | Use `--epochs 5` or `--batch-size 16` in `train_all.py` |

---

## Next Steps

- See **COMMANDS.md** for all command options
- See **README.md** for project overview
- See **USAGE.md** for detailed usage
