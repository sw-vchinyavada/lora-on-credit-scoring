# Documentation Index

All project documentation files.

---

## Run Instructions

| File | Use when |
|------|----------|
| **[QUICKSTART.md](QUICKSTART.md)** | First time setup — step-by-step with prerequisites |
| **[SETUP.md](SETUP.md)** | Create virtual environment (venv) with python3 |
| **[COMMANDS.md](COMMANDS.md)** | You need a specific command or option |

---

## Usage

| File | Use when |
|------|----------|
| **[USAGE.md](USAGE.md)** | You want to use the dashboard, models, or results |

---

## Quick Command Summary

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 scripts/generate_data.py --dataset german_credit
python3 scripts/train_all.py --data-path german_credit --epochs 15
streamlit run streamlit_app/app.py
```
