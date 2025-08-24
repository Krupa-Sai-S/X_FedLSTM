# DED-LSTM (Federated + XAI) — Chronic Disease Monitoring

A clean, production-ready repository for your research project:
**Federated Learning with Explainable Attention-based LSTM for Monitoring Chronic Diseases**.

This repo ships with:
- ✅ Ready-to-run folder structure
- ✅ `requirements.txt` inferred from your notebook
- ✅ Config-driven training script (`train.py`)
- ✅ Reproducible runs with seeds & checkpoints
- ✅ MIT License, Contributing guide, and Citation file

> Your original notebook is preserved under [`notebooks/X_FedLSTM.ipynb`](notebooks/X_FedLSTM.ipynb).

---

## Quickstart

```bash
# 1) Clone and enter
git clone https://github.com/<your-username>/ded-lstm-federated-xai.git
cd ded-lstm-federated-xai

# 2) Create environment
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install --upgrade pip
pip install -r requirements.txt

# 3) Train (uses defaults in config/default.yaml)
python scripts/train.py --config config/default.yaml

# 4) Evaluate
python scripts/evaluate.py --checkpoint outputs/checkpoints/best.pt --config config/default.yaml
```

> Tip: Large datasets/models are ignored by Git (.gitignore). Put them in `data/` and `models/` locally or use DVC/Git LFS.

---

## Project Structure

```
ded-lstm-federated-xai/
├── config/
│   └── default.yaml
├── notebooks/
│   └── X_FedLSTM.ipynb
├── scripts/
│   ├── train.py
│   └── evaluate.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── engine.py
│   ├── metrics.py
│   └── models/
│       ├── __init__.py
│       └── ded_lstm.py
├── tests/
│   └── test_smoke.py
├── outputs/           # created at runtime
├── requirements.txt
├── LICENSE
├── CONTRIBUTING.md
├── CITATION.cff
└── README.md
```

---

## Configuration

All key settings live in `config/default.yaml`:

- **data:** paths, sequence/window length, feature columns
- **model:** embedding size, hidden size, attention, dropout, number of classes
- **train:** epochs, batch size, optimizer, LR, scheduler, device
- **federated:** number of clients, rounds, aggregation (FedAvg), local epochs
- **xai:** attention export, SHAP/Integrated Gradients flags

Override any setting via CLI, e.g.:
```bash
python scripts/train.py --config config/default.yaml train.epochs=50 model.hidden_size=256
```

---

## Federated Setup (High-level)

1. Split dataset across `N` clients (non-iid by default).
2. Each client trains locally for `E` epochs.
3. Server aggregates model weights with FedAvg.
4. Repeat for `R` rounds; evaluate centrally.
5. Export attention maps & per-feature importances (XAI).

---

## Citing

If this repository helps your research, please cite using `CITATION.cff`.