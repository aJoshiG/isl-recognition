# Real-time Indian Sign Language Recognition in the Browser

> **Status: work in progress.** Phase 1 (environment and repo setup) is done. There are no results yet, and this README grows as the project does.

A web app that recognises isolated **Indian Sign Language (ISL)** word signs live from a webcam, running entirely in the browser. The model reads **MediaPipe Holistic body and hand landmarks**, not raw pixels, so it stays small, fast and trainable on a single laptop GPU.

The project also asks one research question: **does pretraining on a large American Sign Language dataset (Google ISLR) improve ISL recognition when ISL data is scarce?**

## Planned pipeline

```
webcam → MediaPipe Holistic (543 landmarks/frame) → preprocessing → Transformer → sign prediction
```

## Setup

Requires Python 3.10 or 3.11. Tested on Windows 11 with an RTX 4060 Laptop GPU (8 GB) and CUDA 12.6 PyTorch.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # exact versions: requirements-lock.txt
python scripts/check_env.py       # verifies PyTorch/CUDA and MediaPipe Holistic
pytest
```

**Version pinning:** `mediapipe==0.10.21` is pinned on purpose. INCLUDE, the Kaggle ASL data and the browser demo must all use the same Holistic landmark layout (543 points: face 468, left hand 21, pose 33, right hand 21). That pin requires `numpy<2`, which in turn caps `pandas` and `pyarrow` (see comments in `requirements.txt`).

## Repository layout

```
configs/      YAML configs (data, model, train)
scripts/      download, landmark extraction, environment check
src/          data loaders, preprocessing, models, training
experiments/  transfer-learning experiments and results
web/          browser demo
tests/        unit and parity tests
assets/       figures for this README
```

## Datasets (planned)

- **INCLUDE**: ISL, AI4Bharat / IIT Madras. The primary dataset.
- **Google Isolated Sign Language Recognition** (`asl-signs`, Kaggle): ASL, used for pretraining only.
