# 🛡 SENTINEL
**Offline Neuro-Symbolic Decision Intelligence System for Industrial Environments**

MUJ DS4270 Major Project · Kaustubh Ghale (229309086) · Supervisor: Dr. Shweta Redkar

---

## What you need to do (in order)

### Step 1 — Place your datasets

Your directory should look like this:

```
sentinel/
├── data/
│   ├── vision/
│   │   ├── train/
│   │   │   ├── images/
│   │   │   │   ├── crazing/       ← your NEU images
│   │   │   │   ├── inclusion/
│   │   │   │   ├── patches/
│   │   │   │   ├── pitted_surface/
│   │   │   │   ├── rolled-in_scale/
│   │   │   │   └── scratches/
│   │   │   └── labels/            ← YOLO .txt annotation files
│   │   └── val/
│   │       ├── images/
│   │       └── labels/
│   ├── turbofan/
│   │   ├── train_FD001.txt        ← you already have these
│   │   ├── test_FD001.txt
│   │   └── RUL_FD001.txt
│   ├── milling/
│   │   └── processed/
│   │       └── mill.csv
│   └── knowledge_docs/
│       └── maintenance_manual.txt ← move your existing one here
├── yolov8n.pt                     ← keep at root (base weights)
```

**Move `maintenance_manual.txt`** from the project root into `data/knowledge_docs/`.

---

### Step 2 — Install dependencies

```bash
python -m venv venv
venv\Scripts\activate          # Windows

pip install -r requirements.txt
```

**If Prophet fails on Windows (Stan backend error):**
```bash
pip install cmdstanpy
python -m cmdstanpy.install_cmdstan
set STAN_BACKEND=CMDSTANPY     # run this before any prophet usage
```

---

### Step 3 — Install Ollama (for LLM reasoning)

1. Download from https://ollama.com/download
2. Open a terminal and run:
```bash
ollama serve
```
3. In a second terminal:
```bash
ollama pull llama3
```
Keep `ollama serve` running in the background whenever you use SENTINEL.

> **Note:** If Ollama isn't running, SENTINEL still works — you just get symbolic reasoning without the LLM explanation layer.

---

### Step 4 — Run one-time setup (train all models + build index)

```bash
python scripts/setup.py
```

This does three things:
1. **Trains YOLOv8n** on your NEU dataset (~2-4 hours on CPU, go do something else)
2. **Trains Prophet** on NASA Turbofan FD001 (fast, ~5 minutes)
3. **Builds FAISS index** from your knowledge_docs folder (fast)

For milling dataset instead:
```bash
python scripts/setup.py --dataset milling
```

Saved model locations:
- YOLOv8 weights → `data/models/best.pt`
- Prophet model → `data/models/prophet.pkl`
- FAISS index → `data/models/faiss.index`

---

### Step 5 — Launch

```bash
streamlit run ui/app.py
```

Opens at `http://localhost:8501`

---

## Training YOLOv8 separately (if setup.py times out)

```bash
python vision/train_yolo.py
```

If you want to resume or just test with the base weights first, the app will warn you but still function — it falls back to `yolov8n.pt`.

---

## Project Structure

```
sentinel/
├── config.yaml              ← all paths and hyperparameters
├── data.yaml                ← YOLO dataset config
├── requirements.txt
├── utils/common.py          ← config loader, logger, pytorch patch
├── vision/
│   ├── train_yolo.py
│   └── inference.py
├── forecasting/
│   └── forecaster.py        ← handles both turbofan and milling
├── knowledge_store/
│   └── rag.py               ← FAISS builder + retriever
├── reasoning/
│   └── engine.py            ← symbolic rules + Llama3
├── scripts/
│   └── setup.py             ← run this once
└── ui/
    └── app.py               ← streamlit app
```

---

## FAQ

**Q: Do I need a GPU?**
No. Everything runs on CPU. YOLO training is slow (~3h) but works.

**Q: My YOLO training crashed midway.**
Run `python vision/train_yolo.py` again — ultralytics resumes from the last checkpoint if `data/models/yolo_run/` exists.

**Q: Prophet gives a Stan/cmdstan error.**
Run `set STAN_BACKEND=CMDSTANPY` in your terminal before training, or add it to your venv activation script.

**Q: The reasoning tab says LLM unavailable.**
Ollama isn't running. Open a new terminal, run `ollama serve`. The symbolic decision still works without it.

**Q: I want to add more industrial documents to the knowledge base.**
Drop them (PDF/TXT/DOCX) into `data/knowledge_docs/` and click "Rebuild Index" in the Knowledge tab, or run:
```bash
python knowledge_store/rag.py --build
```
