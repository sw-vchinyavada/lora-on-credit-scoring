# Setup Guide — Virtual Environment and Dependencies

This guide covers creating a virtual environment and installing dependencies using **python3**.

---

## Check Python Version

Verify you have Python 3.9 or higher:

```bash
python3 --version
```

You should see something like `Python 3.9.x` or higher.

---

## Create Virtual Environment

Always use **python3** to create the venv:

```bash
cd /path/to/lora-project
python3 -m venv venv
```

**What this does:**
- Creates a `venv` folder in your project
- Puts an isolated Python and pip inside it
- Keeps project packages separate from your system

---

## Activate Virtual Environment

After creating, activate it before running any scripts.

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

**How to know it worked:** Your terminal prompt will show `(venv)` at the start.

---

## Install Dependencies (with venv active)

```bash
pip install -r requirements.txt
```

Or use python3 to ensure the right pip:
```bash
python3 -m pip install -r requirements.txt
```

---

## Deactivate Virtual Environment

When you're done, leave the venv:

```bash
deactivate
```

---

## Full Setup Sequence (copy-paste)

**Linux / macOS:**
```bash
cd /path/to/lora-project
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt
```

**Windows (adjust the path):**
```bash
cd C:\path\to\lora-project
python3 -m venv venv
venv\Scripts\activate
python3 -m pip install -r requirements.txt
```

If `python3` is not found on Windows, try `py -3 -m venv venv` instead.

---

## Run Scripts with python3

Use `python3` for all project scripts:

```bash
python3 scripts/generate_data.py --dataset german_credit
python3 scripts/train_all.py --data-path german_credit
```

This ensures you use the Python from your venv (when it’s activated).
