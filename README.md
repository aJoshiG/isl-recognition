# Real-time Indian Sign Language Recognition in the Browser

> **Status: work in progress.** Phase 1 (environment and repo setup) is done. There are no results yet, and this README grows as the project does.

A web app that recognises isolated **Indian Sign Language (ISL)** word signs live from a webcam, running entirely in the browser. The model reads **MediaPipe Holistic body and hand landmarks**, not raw pixels, so it stays small, fast and trainable on a single laptop GPU.

The project also asks one research question: **does pretraining on a large American Sign Language dataset (Google ISLR) improve ISL recognition when ISL data is scarce?**

## Planned pipeline

```
webcam → MediaPipe Holistic (543 landmarks/frame) → preprocessing → Transformer → sign prediction
```

## Planned features

Beyond the core recognise-from-webcam pipeline:

1. **Few-shot custom signs:** record 3–5 examples of a new sign in the browser. The app stores the mean embedding as a prototype and recognises the sign by cosine similarity, with no retraining. This is evaluated offline by holding out INCLUDE signs and simulating 1/3/5-shot enrolment.
2. **Open-set handling:** a "no sign / transition" class, plus rejection of low-confidence inputs and inputs far from every prototype. The rejection-threshold trade-off is reported.
3. **Robustness report:** accuracy under mirroring (left-handed signers), hand-landmark dropout (occlusion) and reduced frame rate, plus a small self-recorded webcam test set to measure the gap between lab and real-world conditions.
4. **Transfer analysis:** ASL-pretraining gains broken down by one-handed vs. two-handed signs and by INCLUDE category.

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

## Related work

- **INCLUDE**, the ISL dataset used here (AI4Bharat / IIT Madras).
- **CISLR** (Joshi et al., EMNLP 2022), a corpus for Indian Sign Language recognition.
- **FDMSE-ISL** (Patra et al., 2024, arXiv:2407.14224), a larger ISL dataset available to researchers on request. This pipeline is dataset-agnostic, so it could be plugged in to scale up.

Full citations will be added as the project progresses.
