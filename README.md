# Real-time Indian Sign Language Recognition in the Browser

> **Status: work in progress.** Done: setup, data pipeline, preprocessing and augmentation, GRU baseline, Transformer (built and unit-tested). Next: signer-independent split, GRU vs. Transformer comparison on it, full INCLUDE. Every number below comes from a run saved in `experiments/`.

A web app that recognises isolated **Indian Sign Language (ISL)** word signs live from a webcam, running entirely in the browser. The model reads **MediaPipe Holistic body and hand landmarks**, not raw pixels, so it stays small, fast and trainable on a single laptop GPU.

The project also asks one research question: **does pretraining on a large American Sign Language dataset (Google ISLR) improve ISL recognition when ISL data is scarce?**

## Planned pipeline

```
webcam → MediaPipe Holistic (543 landmarks/frame) → preprocessing → Transformer → sign prediction
```

## Planned features

Beyond the core recognise-from-webcam pipeline:

1. **Few-shot custom signs:** record 3–5 examples of a new sign in the browser. The app stores the mean embedding as a prototype and recognises the sign by cosine similarity, with no retraining. Evaluation plan:
   - **Signs held out of training:** a separate few-shot model never sees 10 frozen INCLUDE-50 signs (listed in `configs/data.yaml`).
   - **Episodic:** each episode enrols k random clips per held-out sign and classifies the remaining clips. Results are the mean and 95% confidence interval over many episodes.
   - **Two settings:** *same-signer* (enrolment and query clips from the same signer, as in the app) and *cross-signer* (from different signers). The gap between them shows how much a prototype captures the person rather than the sign.
   - **No tuning on held-out signs:** anything tuned uses validation videos of the trained signs.
   - **Later, on full INCLUDE (263 signs):** repeat with about 30–50 held-out signs, for both a from-scratch and an ASL-pretrained encoder.
2. **Open-set handling:** a "no sign / transition" class, plus rejection of low-confidence inputs and inputs far from every prototype. The rejection-threshold trade-off is reported.
3. **Robustness report:** accuracy under mirroring (left-handed signers), hand-landmark dropout (occlusion) and reduced frame rate, plus a small self-recorded webcam test set to measure the gap between lab and real-world conditions.
4. **Transfer analysis:** ASL-pretraining gains broken down by one-handed vs. two-handed signs and by INCLUDE category.

## Results so far

### GRU baseline, INCLUDE-50, official split

| Model | Params | Test top-1 (95% CI) | Test top-5 | Mean per-class | Test clips |
|---|---|---|---|---|---|
| BiGRU (2 layers, 256 units per direction) | 2.13M | **97.4%** (94.1–98.9%) | 100% | 98.3% | 192 (49 signs) |

Source: [`experiments/gru_include50/`](experiments/gru_include50/). Training took 1.7 min on an RTX 4060 Laptop GPU; the best epoch (106) was chosen on validation only.

- **Errors:** 5 of 192. Four are `Year` clips from **one signer** (consecutive files MVI_4635–4638), all predicted as `Monday`; one is `Boy` predicted as `Girl`, from the darker `.MP4` session. Errors cluster by signer.
- **By session:** `.MOV` 97.8% (178 clips), `.MP4` 92.9% (14 clips).
- **By handedness:** one-handed 98.7% (76 clips), two-handed 96.6% (116 clips).

**Caveat:** the official split appears to put the same signers in train and test, and each signer typically records 3 repetitions of a sign. A test clip can therefore have a near-identical training clip from the same person and session, so this number measures recognition of *known signers*. Validation also saturated at 100% (77 clips), so it can no longer distinguish models. A **signer-independent** evaluation (held-out signers, from the hand-verified signer IDs) is the next step and is expected to be lower.

**GRU vs. Transformer:** both models reach 100% on the 77 official validation clips, so the official split cannot separate them. The comparison will be reported on the signer-independent split only. The Transformer has not been evaluated on the official test set.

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
scripts/      download, landmark extraction, visualisation, derived labels
src/          data loaders, preprocessing, models, training
experiments/  transfer-learning experiments and results
web/          browser demo
tests/        unit and parity tests
assets/       figures for this README
```

## Data

### Getting INCLUDE-50 and extracting landmarks

```bash
python scripts/download_include.py fetch-splits             # official splits (AI4Bharat/INCLUDE, pinned commit)
python scripts/download_include.py index                    # read the contents of all 44 zips remotely (~1.5 min)
python scripts/download_include.py fetch-videos include50   # 958 videos, 13.0 GB (not the 45.5 GB of zips they span)
python scripts/extract_landmarks.py include50 --workers 8   # MediaPipe Holistic -> [frames, 543, 3]; ~14 min on CPU
python scripts/visualize_landmarks.py "Adjectives/1. loud/MVI_5177.MOV"   # sanity-check overlay
python scripts/derive_handedness.py                         # one- vs two-handed label per sign
```

`fetch-videos` reads single videos out of the remote zips with HTTP range requests, checks each one's CRC, retries, and resumes. INCLUDE-50 videos are spread over 35 of the 44 category zips, so fetching whole zips would download 3.5× more data.

### Notes on the INCLUDE release

Found while building the pipeline, and handled in code:

- **The splits are not in the Zenodo zips** (the Zenodo README says they are). The official train/val/test lists are in the authors' [code repository](https://github.com/AI4Bharat/INCLUDE), pinned here to one commit.
- **The INCLUDE-50 and INCLUDE splits are not nested.** The same video can be *test* in INCLUDE-50 and *train* in INCLUDE. Each experiment here uses a single split from start to finish.
- The split lists name 605 videos as `.MOV` that ship as `.MP4`, so videos are matched by path without the extension.
- Class `secondnumber` (8 videos) is listed in the INCLUDE split but its videos are not on Zenodo: 262 of 263 classes are usable. Not in INCLUDE-50.
- In INCLUDE-50, sign `dry` has no test videos, so test accuracy covers 49 signs.
- The 86 `.MP4` videos come from a different recording session (darker room, signer farther away). Hand detection there is lower (left 67%, right 58% of frames, vs. 84% / 75% for `.MOV`). Higher input resolution did not help (checked on 5 videos), so the cause is the recording conditions.

**INCLUDE-50 extraction, measured:** 958/958 videos extracted, 0 failures. All 1920×1080 at 25 fps, 36–154 frames (median 60). Face and pose detected in 99.9% of frames; left hand 82%, right hand 74%. Missing hands occur mostly mid-sign from motion blur, so masking and hand-dropout augmentation matter.

### Derived labels

- **One- vs two-handed** (not part of INCLUDE; derived for the transfer analysis). Per video, a hand counts as used if its pose wrist is raised at least 0.6 shoulder widths above its rest position in at least 15% of frames. Pose wrists are used instead of hand detections because hands are often undetected in the darker session. Each sign gets a **majority vote over its videos**. Result: 29 two-handed and 21 one-handed signs, 49 of 50 unanimous, and no sign changes label for any threshold from 0.05 to 0.25 ([`experiments/handedness_include50.csv`](experiments/handedness_include50.csv)). Every one-handed video in INCLUDE-50 is signed with the right hand.
- **Few-shot holdout:** 10 signs, stratified by handedness, seed 42 ([`experiments/fewshot_holdout_include50.json`](experiments/fewshot_holdout_include50.json)). Only the separate few-shot model is trained without them; headline models use all signs.

### Datasets

- **INCLUDE** (ISL, AI4Bharat / IIT Madras, CC BY 4.0): the primary dataset.
- **Google Isolated Sign Language Recognition** (`asl-signs`, Kaggle): ASL, used for pretraining only. Its landmark layout was checked against a real file and matches ours (face, left hand, pose, right hand; 468 face points).

## Related work

- **INCLUDE**, the ISL dataset used here (AI4Bharat / IIT Madras).
- **CISLR** (Joshi et al., EMNLP 2022), a corpus for Indian Sign Language recognition.
- **FDMSE-ISL** (Patra et al., 2024, arXiv:2407.14224), a larger ISL dataset available to researchers on request. This pipeline is dataset-agnostic, so it could be plugged in to scale up.

Full citations will be added as the project progresses.
