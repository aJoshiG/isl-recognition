# Real-time Indian Sign Language Recognition in the Browser

> **Status: work in progress.** Done: setup, data pipeline, preprocessing and augmentation, GRU baseline, Transformer, signer-independent evaluation of both on INCLUDE-50, landmarks extracted for full INCLUDE (4,284 videos). Next: train on full INCLUDE (262 usable signs), then ASL pretraining. Every number below comes from a run saved in `experiments/`.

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

**Caveat:** the official split appears to put the same signers in train and test, and each signer typically records 3 repetitions of a sign. A test clip can therefore have a near-identical training clip from the same person and session, so this number measures recognition of *known signers*. Validation also saturated at 100% (77 clips), so it cannot distinguish models. The signer-independent evaluation below fixes both problems.

### Signer-independent evaluation, INCLUDE-50 (GRU vs. Transformer)

INCLUDE publishes no signer IDs, so they were recovered: videos were clustered by outfit colour, then outfits were merged into people by face review (`scripts/cluster_signers.py`). Result: **30 anonymous signers**. On the official split, **185 of 192 test clips** have the same signer signing the same sign in train, which explains the 97% above.

**Protocol:** 5-fold cross-validation **grouped by signer** (`scripts/make_signer_folds.py`, frozen in [`experiments/signer_folds_include50.csv`](experiments/signer_folds_include50.csv)). In fold *k*, test = signers of fold *k*, validation = fold *k*+1 (early stopping also only sees unseen signers), train = the other 3 folds (≈570 clips). Outfits that *might* be the same person (judged different in review) are kept in the same fold, so a missed merge cannot leak. Every sign keeps ≥ 2 training signers in every fold. Each of the 958 clips is tested exactly once.

| Model | Params | Top-1, mean ± std over folds | Pooled top-1 (95% CI), 958 clips | Top-5 |
|---|---|---|---|---|
| BiGRU (2 × 256 per direction) | 2.13M | **87.6% ± 7.1** | 87.5% (85.2–89.4%) | 97.8% |
| Transformer (4 layers, d=192) | 1.31M | **86.9% ± 4.7** | 86.9% (84.6–88.8%) | 97.7% |

Source: [`experiments/signer_cv_include50.json`](experiments/signer_cv_include50.json), per-fold runs in `experiments/<model>_include50_si_f<k>/`.

- **Unseen signers cost about 10 points** compared with the official split (97.4% → 87.5% for the GRU).
- **The two models are tied.** On the same 958 clips the GRU alone is wrong on 57, the Transformer alone on 63 (exact McNemar test p = 0.65). The Transformer does it with 39% fewer parameters and varies less across folds (std 4.7 vs. 7.1). Its real test is ASL pretraining, where its larger-data advantage should show.
- **Who signs matters more than which model.** Per-signer accuracy ranges from 46% to 100%. The hardest signers (S1: 46% GRU / 54% Transformer; S23: 52% / 68%) are in fold 1, which also holds most of the darker `.MP4` session (GRU 64%, Transformer 78% on those 45 clips).
- **One-handed signs are not easier** here: on fold 1, one-handed accuracy is 66% (GRU) / 76% (Transformer) against 88% / 87% two-handed.

#### Why some signers score low

`experiments/signer_analysis.py` checks the lowest-scoring signers against easy explanations ([`signer_analysis_include50.csv`](experiments/signer_analysis_include50.csv)). Accuracy is the mean of both models. The key control is **the same signs performed by other signers**: if those are also hard, the signs are to blame, not the signer.

| Signer | Accuracy | Same signs, other signers | Right-hand detection | Session | One-handed signs | Most frequent error |
|---|---|---|---|---|---|---|
| S1 | 50% | 93% | 87% | .MOV | 83% | goodmorning → good |
| S23 | 60% | 69% | 78% | .MP4 | 52% | monday → year |
| S17 | 68% | 77% | 61% | .MOV | 58% | year → monday |
| S16 | 69% | 95% | 78% | .MOV | 71% | girl, black → summer |
| S18 | 73% | 92% | 84% | .MOV | 27% | smalllittle → thankyou / monday |
| *all signers* | *87%* | | *73%* | | | |

What was ruled out, across all 30 signers (Spearman correlation with signer accuracy):
- **Hand detection is not the main cause** (ρ = 0.25 for the right hand, 0.03 for the left). S1 and S16 have normal or above-average detection; S22 is in the dark `.MP4` session with only 39% right-hand detection and still scores 90%.
- **Left-handed signing is not the cause:** in all 397 one-handed clips, from every signer, the active hand is the right one (pose-wrist rule from `src/data/handedness.py`).
- **Recording session** has a weak effect (ρ = −0.30 with the `.MP4` share). Only S23 among the worst five is from that session.
- **Clip length** has no effect (ρ = −0.07), though S1 signs slower than average (median 76 frames vs. 60).

Likely causes:
- **Signer-specific execution (S1, S16, S18):** they fail on signs that other signers get right 92–95% of the time, and the errors are *consistent*. All 4 of S1's `goodmorning` clips are read as `good` by both models, which suggests the second part of this compound sign (GOOD + MORNING) is executed differently from the training signers. S16's errors collapse onto one class (`summer`) across several signs made near the face. With only 2–4 training signers per sign, a signing style not seen in training is not covered. More signers per sign (e.g. FDMSE-ISL) is the direct fix.
- **Hard signs (S23, S17):** their gaps are small (−8 to −9 points) because they recorded the hardest signs in INCLUDE-50: `fall` (13% for all signers), `year` (53%), and the `monday`/`year` pair, which is confused in both directions and was already the main error on the official split.

These are hypotheses from landmark statistics and error patterns, not from inspecting the videos frame by frame.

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
python scripts/download_include.py fetch-videos include     # full INCLUDE: 4,284 videos, 57.8 GB (resumable; skips videos on disk)
python scripts/extract_landmarks.py include --workers 12    # skips videos already extracted; ~55 min for the remaining 3,326 on CPU
python scripts/visualize_landmarks.py "Adjectives/1. loud/MVI_5177.MOV"   # sanity-check overlay
python scripts/derive_handedness.py                         # one- vs two-handed label per sign
python scripts/cluster_signers.py cluster                   # outfits + face sheets for human review
python scripts/cluster_signers.py apply                     # after review -> anonymous signer IDs
python scripts/make_signer_folds.py                         # signer-grouped 5-fold split (frozen CSV)
python experiments/signer_cv.py --models gru transformer    # train + evaluate every fold (~20 min)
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

**Full INCLUDE extraction, measured:** 4,284/4,284 videos extracted (262 signs, 15 categories), 0 failures. Official split: 3,121 train, 347 val, 816 test. All 1920×1080 at 25 fps, 33–154 frames (median 62). Face and pose detected in 99.9% of frames; left hand 82%, right hand 73%. The `.MP4` session again has lower hand detection (left 69%, right 62% vs. 84% / 75% for `.MOV`). Only 3 videos have pose in fewer than 90% of frames (lowest 89%), and every video has at least one hand detected. The landmarks take 1.7 GB.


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
