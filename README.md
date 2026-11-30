# Real-time Indian Sign Language Recognition in the Browser

**[▶ Live demo](https://ajoshig.github.io/isl-recognition/)**: runs entirely in your browser; the camera image never leaves your device. Recognises 262 isolated INCLUDE word signs, and you can teach it new signs from 3 examples.

![Teaching the demo a new sign ("love") with 3 examples, then recognising it live](assets/demo.gif)

*Teaching the demo a new sign ("love") with 3 examples; shown at 2x speed.*

> **Status: complete.** All planned phases are finished: data pipeline (MediaPipe landmarks for all 4,284 INCLUDE videos), GRU baseline and Transformer, signer-independent evaluation on INCLUDE-50 and full INCLUDE (262 usable signs), idle-frame trimming, ASL pretraining on Google ISLR and the [transfer experiment](#transfer-experiment-does-asl-pretraining-help-isl-when-data-is-scarce), [open-set handling](#open-set-staying-silent-between-signs-and-on-signs-it-does-not-know), [few-shot enrolment](#few-shot-enrolling-new-signs-from-a-few-clips), the [final demo model](#final-demo-model), the [browser demo](#browser-demo) ([live](https://ajoshig.github.io/isl-recognition/)) and an [offline robustness report](#robustness-offline-include). ASL pretraining lifts unseen-signer accuracy from 32.4% to 52.0% with 1 clip per sign, and from 76.8% to 78.8% with all the data. Known gaps are listed under [Limitations](#limitations). Every number below comes from a run saved in `experiments/`.

A web app that recognises isolated **Indian Sign Language (ISL)** word signs live from a webcam, running entirely in the browser. The model reads **MediaPipe Holistic body and hand landmarks**, not raw pixels, so it stays small, fast and trainable on a single laptop GPU.

The project also asks one research question: **does pretraining on a large American Sign Language dataset (Google ISLR) improve ISL recognition when ISL data is scarce?**

## Pipeline

```
webcam → MediaPipe Holistic (543 landmarks/frame) → preprocessing → Transformer → sign prediction
```

## Features

Beyond the core recognise-from-webcam pipeline:

1. **Few-shot custom signs:** record a few examples of a new sign in the browser. The app stores the mean embedding as a prototype and recognises the sign by cosine similarity, with no retraining. Evaluated offline on 40 held-out INCLUDE signs (see [few-shot](#few-shot-enrolling-new-signs-from-a-few-clips)) and built into the [browser demo](#browser-demo) as "Teach a new sign".
2. **Open-set handling:** a "no sign" class trained on rest and sign transitions, plus rejection of low-confidence inputs and inputs far from every class centroid. Evaluated with a sliding window over continuous recordings (see [open-set](#open-set-staying-silent-between-signs-and-on-signs-it-does-not-know)).
3. **Robustness report:** accuracy under mirroring (left-handed signers), hand-landmark dropout (occlusion) and reduced frame rate, measured offline on INCLUDE (see [robustness](#robustness-offline-include)). A self-recorded webcam test set for the gap between lab and real-world conditions was not made (see [Limitations](#limitations)).
4. **Transfer analysis:** ASL-pretraining gains broken down by one-handed vs. two-handed signs and by INCLUDE category (see [the transfer experiment](#transfer-experiment-does-asl-pretraining-help-isl-when-data-is-scarce)).

## Results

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

INCLUDE publishes no signer IDs, so they were recovered: videos were clustered by outfit colour, then outfits were merged into people by face review (`scripts/cluster_signers.py`). Result: **25 anonymous signers** (first 30; a later face *and clothing* review on full INCLUDE showed that S21 = S3, S19 = S26 = S29 = S13 and S24 = S23. Each of these groups was already kept in one fold by the lookalike guard, so the folds and all results below are unchanged; only the IDs were merged). On the official split, **185 of 192 test clips** have the same signer signing the same sign in train, which explains the 97% above.

**Protocol:** 5-fold cross-validation **grouped by signer** (`scripts/make_signer_folds.py`, frozen in [`experiments/signer_folds_include50.csv`](experiments/signer_folds_include50.csv)). In fold *k*, test = signers of fold *k*, validation = fold *k*+1 (early stopping also only sees unseen signers), train = the other 3 folds (≈570 clips). Outfits that *might* be the same person (judged different in review) are kept in the same fold, so a missed merge cannot leak. Every sign keeps ≥ 2 training signers in every fold. Each of the 958 clips is tested exactly once.

| Model | Params | Top-1, mean ± std over folds | Pooled top-1 (95% CI), 958 clips | Top-5 |
|---|---|---|---|---|
| BiGRU (2 × 256 per direction) | 2.13M | **87.6% ± 7.1** | 87.5% (85.2–89.4%) | 97.8% |
| Transformer (4 layers, d=192) | 1.31M | **86.9% ± 4.7** | 86.9% (84.6–88.8%) | 97.7% |

Source: [`experiments/signer_cv_include50.json`](experiments/signer_cv_include50.json), per-fold runs in `experiments/<model>_include50_si_f<k>/`.

- **Unseen signers cost about 10 points** compared with the official split (97.4% → 87.5% for the GRU).
- **The two models are tied.** On the same 958 clips the GRU alone is wrong on 57, the Transformer alone on 63 (exact McNemar test p = 0.65). The Transformer does it with 39% fewer parameters and varies less across folds (std 4.7 vs. 7.1). Its real test is ASL pretraining, where its larger-data advantage should show.
- **Who signs matters more than which model.** Per-signer accuracy ranges from 46% to 100%. The hardest signers (S1: 46% GRU / 54% Transformer; S23: 64% / 78%) are in fold 1, which also holds most of the darker `.MP4` session (GRU 64%, Transformer 78% on those 45 clips).
- **One-handed signs are not easier** here: on fold 1, one-handed accuracy is 66% (GRU) / 76% (Transformer) against 88% / 87% two-handed.

#### Why some signers score low

`experiments/signer_analysis.py` checks the lowest-scoring signers against easy explanations ([`signer_analysis_include50.csv`](experiments/signer_analysis_include50.csv)). Accuracy is the mean of both models. The key control is **the same signs performed by other signers**: if those are also hard, the signs are to blame, not the signer.

| Signer | Accuracy | Same signs, other signers | Right-hand detection | Session | One-handed signs | Most frequent error |
|---|---|---|---|---|---|---|
| S1 | 50% | 93% | 87% | .MOV | 83% | goodmorning → good |
| S17 | 68% | 77% | 61% | .MOV | 58% | year → monday |
| S16 | 69% | 95% | 78% | .MOV | 71% | girl, black → summer |
| S23 | 71% | 76% | 75% | .MP4 | 42% | monday → year |
| S18 | 73% | 92% | 84% | .MOV | 27% | smalllittle → thankyou / monday |
| *all signers* | *87%* | | *73%* | | | |

What was ruled out, across all 25 signers (Spearman correlation with signer accuracy):
- **Hand detection is not the main cause** (ρ = 0.23 for the right hand, 0.08 for the left). S1 and S16 have normal or above-average detection; S22 is in the dark `.MP4` session with only 39% right-hand detection and still scores 90%.
- **Left-handed signing is not the cause:** in all 397 one-handed clips, from every signer, the active hand is the right one (pose-wrist rule from `src/data/handedness.py`).
- **Recording session** has a weak effect (ρ = −0.23 with the `.MP4` share). Only S23 among the worst five is from that session.
- **Clip length** has no clear effect (ρ = 0.14), though S1 signs slower than average (median 76 frames vs. 60).

Likely causes (**hypotheses, not visually verified**: inferred from landmarks and error patterns; the `fall` and `goodmorning` videos have not been watched to confirm sign variants or rule out labelling errors):
- **Signer-specific execution (S1, S16, S18):** they fail on signs that other signers get right 92–95% of the time, and the errors are *consistent*. All 4 of S1's `goodmorning` clips are read as `good` by both models, which suggests the second part of this compound sign (GOOD + MORNING) is executed differently from the training signers. S16's errors collapse onto one class (`summer`) across several signs made near the face. With only 2–4 training signers per sign, a signing style not seen in training is not covered. More signers per sign (e.g. FDMSE-ISL) is the direct fix.
- **Hard signs (S23, S17):** their gaps are small (−5 to −8 points) because they recorded the hardest signs in INCLUDE-50: `fall` (13% for all signers), `year` (53%), and the `monday`/`year` pair, which is confused in both directions and was already the main error on the official split.

The clips have not been checked by eye, so both explanations remain open questions. `fall` scoring 13% for every signer could equally be a labelling problem or several sign variants under one label.

### Full INCLUDE (262 signs): official split vs. unseen signers

**Official split** (3,121 train / 347 val / 816 test clips, 262 signs):

| Model | Params | Test top-1 (95% CI) | Test top-5 | Mean per-class | Train time |
|---|---|---|---|---|---|
| BiGRU (2 × 256 per direction) | 2.23M | **97.9%** (96.7–98.7%) | 99.4% | 98.0% | 14.6 min |
| Transformer (4 layers, d=192) | 1.35M | **97.4%** (96.1–98.3%) | 99.3% | 97.7% | 11.3 min |

Source: [`experiments/gru_include/`](experiments/gru_include/), [`experiments/transformer_include/`](experiments/transformer_include/). As on INCLUDE-50, test signers also appear in training, so these numbers measure recognition of known people.

**Signer recovery for full INCLUDE.** Outfit clustering was re-run on all 4,284 videos (`cluster_signers.py --subset include`). Outfits whose videos were already reviewed in INCLUDE-50 inherit that signer ID (`cluster_signers.py seed`), and only the uncertain outfits went to human face review. That review found that four INCLUDE-50 IDs belonged to people already listed (S21 = S3, S19 = S26 = S29 = S13, S24 = S23). Each merged group had already been kept in one INCLUDE-50 fold by the lookalike guard, so no INCLUDE-50 result changed; only the IDs were relabelled. Result: **27 anonymous signers**. The largest, S3, recorded 979 videos covering 261 of the 262 signs, and the smallest recorded 4 videos. Two new outfits that might be existing signers (S31 ~ S22, S32 ~ S27) are kept in the same fold as their lookalike.

**Protocol:** the same signer-grouped 5-fold cross-validation as for INCLUDE-50 ([`experiments/signer_folds_include.csv`](experiments/signer_folds_include.csv)), with two differences:
- **Balanced by clip count:** S3 fills one fold alone (979 clips). The other folds have 818–836 clips each.
- **At least 1 training signer per sign, not 2:** 32 signs have only two signers, and one of them is always S3, so a minimum of 2 is impossible. Two signs (`nice`, `thin`) were signed by S3 alone, so they cannot be tested on an unseen signer; they are excluded from this experiment only (4,276 of 4,284 clips evaluated, 261 classes trained per fold).

| Model | Params | Top-1, mean ± std over folds | Pooled top-1 (95% CI), 4,276 clips | Top-5 |
|---|---|---|---|---|
| BiGRU (2 × 256 per direction) | 2.23M | **73.9% ± 1.9** | 74.0% (72.6–75.2%) | 91.6% |
| Transformer (4 layers, d=192) | 1.35M | **75.1% ± 4.0** | 75.0% (73.7–76.3%) | 91.9% |

Source: [`experiments/signer_cv_include.json`](experiments/signer_cv_include.json), per-fold runs in `experiments/<model>_include_si_f<k>/`.

- **Unseen signers cost about 23 points on full INCLUDE** (97.9% → 74.0% for the GRU), against about 10 on INCLUDE-50. Likely reasons: 5× more classes to separate, and thinner signer coverage. Over all signs and folds, 66% of sign/fold pairs have at most 3 training signers (51% on INCLUDE-50), and some have just 1 (the INCLUDE-50 minimum is 2).
- **The Transformer is ahead by 1 point, but the difference is not significant.** On the same 4,276 clips the GRU alone is wrong on 384 and the Transformer alone on 338 (exact McNemar test p = 0.094). This time the Transformer varies *more* across folds (std 4.0 vs. 1.9).
- **The held-out-S3 fold (fold 1)** scores 74.4% (GRU) and 71.9% (Transformer). Here the model has never seen S3, who recorded 23% of all clips.
- **Two-handed signs are slightly easier:** 75.3% / 76.8% (GRU / Transformer) vs. 72.0% / 72.5% for one-handed.
- **Per-signer accuracy** ranges from 49–55% (S16) to 100%, ignoring the two signers with only 4–5 clips. S16 is again the hardest signer, as on INCLUDE-50.

### Trimming idle frames (full INCLUDE, unseen signers, Transformer)

INCLUDE clips start and end with the arms down: 39% of all frames are idle (see [Matching the ASL data to INCLUDE](#matching-the-asl-data-to-include)). The optional preprocessing step `trim_idle` keeps only the **active segment**: from the first to the last frame in which a wrist is above a fixed height (1.35 shoulder widths below the shoulder line), plus 2 frames on each side. The rule needs no "rest" reference, so the browser demo can apply the same rule to a live window. It was tested on the same signer folds, seed and hyperparameters as above. The decision rule was fixed before the run: adopt only if pooled accuracy does not drop and no low-body sign (`skirt`, `dress`, `pant`, `fall`, the signs with the smallest active share) loses more than 2 test clips.

| Transformer | Top-1, mean ± std over folds | Pooled top-1, 4,276 clips | Per fold |
|---|---|---|---|
| No trimming | 75.1% ± 4.0 | 75.0% (73.7–76.3%) | 76.2, 71.9, 81.3, 71.4, 74.9 |
| **Trimming** | **77.9% ± 3.9** | **77.8%** (76.5–79.0%) | 79.6, 76.2, 82.4, 72.1, 79.0 |

Source: [`experiments/trim_ablation_include.json`](experiments/trim_ablation_include.json), [`experiments/signer_cv_include_trim.json`](experiments/signer_cv_include_trim.json).

- **+2.8 points, higher in all 5 folds.** On the same clips, only the untrimmed model is wrong on 338 and only the trimmed one on 219 (exact McNemar p = 5×10⁻⁷).
- **The low-body signs did not get worse:** `skirt` 18/19 → 18/19, `dress` 2/20 → 2/20, `pant` 17/20 → 20/20, `fall` 1/15 → 1/15.
- Single seed per setting; the consistency over folds and the paired test make noise an unlikely explanation.
- **Adopted:** `trim_idle` is on for all later runs (ASL pretraining, transfer experiment, demo). The earlier tables were made without it and are kept as recorded; the GRU was not re-run.

### ASL pretraining (Google ISLR, 250 signs)

The same Transformer (1.34 M parameters, trimming on) was trained on 86,010 ASL clips from 19 participants. It was validated on 8,467 clips from 2 held-out participants (P02, P17), with batch size 256, warmup + cosine schedule, and early stopping after 12 epochs without improvement ([`configs/pretrain.yaml`](configs/pretrain.yaml)). It ran for 86 epochs; the best epoch was 74; training took 88 minutes on an RTX 4060 laptop GPU.

| Held-out participant | Clips | Top-1 | Top-5 |
|---|---|---|---|
| P02 | 3,499 | 43.9% | 60.3% |
| P17 | 4,968 | 64.1% | 82.4% |
| **Both** | **8,467** | **55.8%** | **73.3%** |

Source: [`experiments/transformer_asl_pretrain/train_summary.json`](experiments/transformer_asl_pretrain/train_summary.json), [`val_by_participant.json`](experiments/transformer_asl_pretrain/val_by_participant.json) ([`experiments/asl_pretrain_val.py`](experiments/asl_pretrain_val.py)).

- Chance is 0.4% (1 in 250), so the encoder clearly learned ASL signs. This is a sanity check, not a competition score: those use a different split and much larger ensembles.
- The two participants differ by 20 points, the same kind of per-signer spread seen on INCLUDE.
- An earlier run was stopped by the operating system at epoch 34 (out of memory). It was not used. The rerun stores prepared clips as float16 (half the RAM) and can resume from the last epoch.

### Transfer experiment: does ASL pretraining help ISL when data is scarce?

![Top-1 on unseen signers vs. training clips per sign, from scratch vs. ASL-pretrained](assets/transfer_curve.png)

**Protocol** (fixed before any run; [`experiments/transfer.py`](experiments/transfer.py), [`configs/transfer.yaml`](configs/transfer.yaml)):
- **Data:** full INCLUDE, the same signer-grouped 5 folds and trimming as above. Every test signer is unseen. The 5 folds are pooled, so each of the 4,276 clips is tested exactly once per run.
- **Training data per sign:** 1, 3 or 5 clips, or all of them (9.9 on average). The clips are drawn at random from the training folds. The draws are nested (the 1-clip set is inside the 3-clip set), and they depend only on the seed, so both arms train on exactly the same clips. "10 per sign" was left out: a fold's median sign has only 7–11 training clips, so it would be almost the same as "all".
- **Two arms, identical except for the initial weights:**
  - *From scratch:* random initial weights.
  - *ASL-pretrained:* the encoder from the ASL run above, plus a new 261-class head. Training has two stages. For the first 10% of epochs only the head trains and the encoder is frozen; then all layers train, with the encoder at 0.3× the learning rate (often called LP-FT). Training everything at once would push large gradients from the random head into the pretrained encoder.
- **Same budget for both arms:** with 1 clip per sign an epoch is only 5 batches, so small training sets get their epochs, warmup and early-stopping patience stretched to at least 6,000 updates.
- **Seeds 42, 1 and 2** for every cell: 120 runs, 3 seeds × 4 data sizes × 5 folds × 2 arms. The seed changes the clips drawn, the initial weights, the augmentation and the batch order. The *scratch / all / seed 42* cell reuses the earlier trimming runs (`transformer_include_trim_si_f*`). Their saved settings match the new runs on every fold: preprocessing, model, labels, folds, epochs, patience and optimiser. Later code changes leave the arithmetic unchanged.

| Training clips per sign | From scratch | ASL-pretrained | Gain (points) | Gain, per seed | Exact McNemar p, per seed |
|---|---|---|---|---|---|
| 1 | 32.4% ± 1.3 | **52.0%** ± 1.0 | **+19.6** | +18.0, +21.7, +19.0 | < 10⁻⁹⁸ |
| 3 | 63.1% ± 0.8 | **71.2%** ± 1.0 | **+8.2** | +8.4, +8.2, +7.9 | < 10⁻²⁴ |
| 5 | 70.3% ± 1.1 | **75.6%** ± 0.4 | **+5.3** | +5.7, +4.4, +5.8 | < 10⁻⁹ |
| all (9.9) | 76.8% ± 1.1 | **78.8%** ± 0.8 | **+2.0** | +1.6, +2.2, +2.3 | 0.010, 0.0007, 0.0004 |

Top-1 on unseen signers, mean ± std over 3 seeds. Seeds are listed in the order 42, 1, 2. Top-5 rises from 57.9% to 74.9% (1 clip), 85.0% to 89.6% (3), 89.2% to 91.7% (5) and 91.9% to 93.6% (all). Source: [`experiments/transfer_results.json`](experiments/transfer_results.json) and [`.md`](experiments/transfer_results.md) ([`experiments/transfer_report.py`](experiments/transfer_report.py)); per-run outputs in `experiments/transfer_<arm>_k<k>_s<seed>_f<fold>/`.

- **Pretraining helps at every data size, and helps most when data is scarcest.** With 1 clip per sign, accuracy goes from 32% to 52%. The gain shrinks to +8.2, +5.3 and +2.0 points as data grows, which is the usual pattern for transfer learning: the more target data there is, the less a prior matters.
- **The gains are not seed noise.** Every seed improves at every data size. The exact McNemar test compares the two arms on the same 4,276 clips and counts only the clips exactly one arm gets wrong. With all the data, the scratch model alone is wrong on 386–412 clips and the pretrained model alone on 309–319 (p ≤ 0.010 in every seed). At 1 clip the split is about 1,100–1,200 vs. 285–317.
- **Pretraining saves data.** The pretrained model with 3 clips per sign (71.2%) beats the scratch model with 5 clips (70.3%). With 5 clips (75.6%) it comes within 1.2 points of the scratch model trained on all ~10.
- **One- vs. two-handed signs** (derived labels; 107 one-handed signs with 1,774 test clips, 153 two-handed with 2,502): with 1 clip, two-handed signs gain **+23.7** points against **+13.8** for one-handed signs, and the gap holds in all 3 seeds (two-handed +22.8 to +24.8, one-handed +10.4 to +17.4). From 3 clips on, the gains are about equal (all data: one-handed +2.3, two-handed +1.8). The reason is not established. It is not the obvious one: in the ASL phone videos the non-dominant hand is often out of frame, which, if anything, would predict a larger gain for one-handed signs.
- **By category:** with 1 clip, all 15 categories gain, from +5.1 (Seasons, 6 signs) to +28.5 points (Means of Transportation). With all the data, 10 categories gain and 5 lose. The largest gains are Seasons +6.7, Home +5.5, People +4.2 and Pronouns +4.2. Three categories lose in every seed: Clothes −3.5, Days and Time −3.4, Means of Transportation −2.7. That is only 3–18 test clips per seed, the 3 seeds share the same training and test clips, and 15 categories were compared without correcting for multiple comparisons. Treat these as leads to check, not findings. Full table: `breakdown` in [`transfer_results.json`](experiments/transfer_results.json).
- **The earlier 77.8% was a lucky seed.** Over 3 seeds, the from-scratch Transformer on all data scores 76.8% ± 1.1 (75.7%, 76.9% and 77.8% for seeds 1, 2 and 42), so seed 42 was the best of three. Single-seed results earlier in this README (including the +2.8 points from trimming, which was higher in all 5 folds and had p = 5×10⁻⁷) carry about ±1 point of seed noise.
- **Caveats:**
  - Early stopping uses the full validation fold (about 970 clips) in both arms. That is generous in a low-data setting, where a real user with 1 clip per sign would have no large labelled validation set. It is the same for both arms, so the comparison stays fair, but absolute low-data accuracies are optimistic.
  - The fine-tuning settings (10% head-only, 0.3× encoder LR) were not tuned, so the gains may be underestimates.
  - The gains already include the MediaPipe version mismatch between the ASL data (0.9.0.1) and INCLUDE (0.10.21).

### Open-set: staying silent between signs and on signs it does not know

A live demo slides a window over a continuous webcam stream. Most of the time the window holds no complete sign: the signer is at rest, starting a sign, finishing one, or signing something outside the vocabulary. A closed-set classifier always names one of its signs, so the system needs two ways to stay silent:

- **A "no sign" class**, trained on clips that hold no complete sign:
  - **25% are rest frames:** the idle segments that trimming removes.
  - **75% are transitions:** the rest before a sign plus its first 10–40%, the last 10–40% of a sign plus the rest after it, or a 10–40% fragment from inside a sign.

  There are 20% as many no-sign samples as sign clips. All are cut from training-fold clips, and each is processed exactly like a live window ([`configs/data.yaml`](configs/data.yaml) `open_set.no_sign`, `no_sign_records` in [`src/data/datasets/include.py`](src/data/datasets/include.py)).
- **A rejection threshold** on one of two scores:
  - *max softmax:* the top softmax probability;
  - *centroid cosine:* the cosine similarity between the input's embedding and the nearest class centroid. A centroid is the mean embedding of a class's training clips.

  The threshold is set on the **validation** fold only: 95% of its known-sign clips must be accepted ([`src/open_set.py`](src/open_set.py)). A window is answered with a sign only if the top class is not "no sign" and its score passes the threshold.

**Protocol** ([`experiments/openset_runs.py`](experiments/openset_runs.py)):
- **Folds:** the same 5 signer-grouped folds as above, so every test signer is unseen.
- **Unknown signs:** the 40 signs of the frozen few-shot holdout are removed from training and serve as unknown signs. They are stratified by handedness ([`experiments/fewshot_holdout_include.json`](experiments/fewshot_holdout_include.json)).
- **Two arms:** from scratch and ASL-pretrained, with the recipe of the transfer experiment (all training clips, LP-FT for the pretrained arm).
- **One seed (42):** differences of about a point are within noise.

#### The realistic test: a sliding window over continuous recordings

Clip-level tests turned out to be too easy here (see below), so the main test copies what the demo does ([`experiments/stream_eval.py`](experiments/stream_eval.py), [`src/stream.py`](src/stream.py)):

- **Recordings:** each test signer's clips (known signs, unknown signs, everything) are joined in file order into one recording. Every INCLUDE clip starts and ends at rest, so the result looks like a signer signing, returning to rest and signing again. In total there are 184 minutes and 4,284 sign occurrences, about 23 per minute.
- **Windows:** a demo-sized window (64 frames, 2.56 s) every 4 frames, 68,418 windows in all. Each goes through the live pipeline:
  1. skip the model if no wrist is raised;
  2. normalise and trim;
  3. run the model;
  4. apply the rejection threshold.
- **Ground truth per window** comes from how much of a sign's active part the window covers:
  - *full:* at least 90% of one sign. It should name that sign.
  - *transition:* under 50% of every sign. It should stay silent.
  - *ambiguous:* in between, or two signs at once. Not scored.
- **Smoothing:** a sign is shown only once it is the output of 3 windows in a row. This adds 0.48 s of latency.
- **False fire:** a run of the same output that never matches a fully visible sign of that name.

Pooled over 5 folds ([`experiments/stream_eval_results.json`](experiments/stream_eval_results.json)):

| Sliding-window test, unseen signers | From scratch | ASL-pretrained |
|---|---|---|
| Transition windows answered with a sign, argmax only | 73.0% | 85.8% |
| ... with max softmax threshold + smoothing | 18.9% | 16.6% |
| ... with centroid cosine threshold + smoothing | 18.4% | **13.0%** |
| Known signs detected, argmax only | 82.4% | 82.3% |
| Known signs detected, centroid cosine + smoothing | 76.4% | 76.9% |
| Unknown signs that fire, centroid cosine + smoothing | 76.3% | 71.0% |
| False fires per minute, centroid cosine + smoothing | 13.0 | 12.6 |
| ... of which entirely between signs | 0.96 | 0.76 |

*Known signs detected* means the share of known-sign occurrences named correctly in at least one window that shows the whole sign. The test has 5,782 transition windows, 3,559 known-sign occurrences and 628 unknown-sign occurrences.

- **The no-sign class alone is not enough.**
  - With argmax only, 73–86% of transition windows still name a sign.
  - The threshold and the smoothing together bring this down to 13% (ASL, centroid cosine).
  - Of those 13.0 points, 5.3 name the very sign that is starting or ending: the answer is early or late, not wrong.
- **The cost is about 5 points of detection:** 82.3% → 76.9% of known signs (ASL).
- **Silence between signs is mostly solved; the remaining errors happen during signs.**
  - Of 12.6 false fires per minute, only 0.76 fall entirely between signs.
  - The rest are wrong-sign answers while a sign is at least half in view, and fires on unknown signs: 71% of unknown-sign occurrences still fire.
  - Rejecting out-of-vocabulary signs is the weak spot.
- **ASL pretraining with the centroid score gives the fewest transition false triggers:** 13.0%, against 18.4% from scratch, at the same detection rate. This is one seed with no significance test, so it is a lead, not a finding.
- **Caveat on the recordings:**
  - The pauses between joined INCLUDE clips last about 1 s, shorter than the window, so only 13 of 68,418 windows show no raised wrist at all. A real user who pauses longer would trip the raised-wrist gate, which this test barely exercises.
  - The recordings also contain no fidgeting or other gestures that are not signs.

**Why transitions are in the no-sign class.** The first version trained the no-sign class on rest frames only. Both versions were compared on fold 0 ([`experiments/stream_eval_fold0.json`](experiments/stream_eval_fold0.json)):

| Fold 0, sliding-window test | Scratch, rest only | Scratch, + transitions | ASL, rest only | ASL, + transitions |
|---|---|---|---|---|
| Transition windows answered with a sign, argmax only | 95.7% | 67.9% | 92.6% | 79.6% |
| ... centroid cosine + smoothing | 35.4% | **19.8%** | 20.7% | **12.8%** |
| Known signs detected, centroid cosine + smoothing | 77.8% | 76.5% | 80.7% | 81.3% |
| Clip-level top-1, known signs | 78.4% | 80.4% | 83.5% | 85.0% |

Adding transitions cuts transition false triggers by about 40% in both arms, with no loss in detection or accuracy. With rest frames only, the class is trivially easy to recognise (no hand is raised), and the model never learns that half a sign is not a sign.

#### Clip-level results and the rejection trade-off

![Unknown signs rejected vs. known signs accepted, as the threshold moves](assets/open_set_tradeoff.png)

Test clips, pooled over 5 folds ([`experiments/open_set.py`](experiments/open_set.py), [`experiments/open_set_results.json`](experiments/open_set_results.json)):
- 3,651 known-sign clips and 625 unknown-sign clips;
- no-sign samples cut from the test clips the same way as the training ones: 4,968 rest and 11,496 transition samples.

| Clip level, unseen signers | Scratch, max softmax | Scratch, centroid | ASL, max softmax | ASL, centroid |
|---|---|---|---|---|
| Closed-set top-1, known signs | 78.5% | 78.5% | 79.1% | 79.1% |
| Known clips accepted (target: 95% on validation) | 94.6% | 94.6% | 93.9% | 94.3% |
| Accuracy of accepted clips | 81.1% | 81.1% | 82.3% | 82.1% |
| Unknown clips rejected | 25.8% | 25.6% | 30.7% | 30.6% |
| AUROC, known vs. unknown | 0.813 | 0.810 | 0.813 | 0.824 |
| Transition samples answered with a sign | 0.9% | 0.9% | 1.3% | 1.3% |

- **Thresholds set on validation carry over to unseen test signers:** 93.9–94.6% of known test clips are accepted, against the 95% target.
- **Unknown signs are hard to reject.**
  - At the chosen threshold only 26–31% are rejected.
  - Rejecting 80% of them would also reject about 30% of known signs (see the plot).
  - An unknown ISL sign uses the same handshapes and locations as known ones, so it often lands close to a known class.
- **ASL pretraining rejects slightly more unknown signs:** 30.6% vs. 25.6% with centroid cosine. On the same 625 clips, 120 are rejected only by the ASL model and 89 only by the scratch model (exact McNemar p = 0.038). With max softmax the split is 135 vs. 104 (p = 0.052). This is one seed with two scores tested, so it is suggestive at best.
- **Clip-level no-sign numbers are misleading.** Only 0.9–1.3% of transition samples are answered with a sign, against 13–19% of transition windows in the sliding-window test. The test samples are cut exactly like the training samples, while a sliding window sees every offset. That is why the sliding-window test leads this section.

### Few-shot: enrolling new signs from a few clips

The app lets a user teach it a new sign without retraining ("Teach a new sign" in the [browser demo](#browser-demo)):
1. The frozen encoder embeds k recordings of the new sign.
2. Their mean becomes a **prototype**.
3. A new input gets the label of the most similar prototype (cosine similarity).

This works only if the embedding space separates signs the encoder never saw.

**Protocol**, fixed before the run ([`experiments/few_shot.py`](experiments/few_shot.py), [`src/few_shot.py`](src/few_shot.py)):
- **Encoders:** the open-set models above, from scratch and ASL-pretrained. They were trained without the 40 held-out signs, so no model has seen a clip of a held-out sign.
- **Queries:** the fold-k model is tested only on fold k's signers, whom it never saw. Every query is a new sign from a new signer.
- **Episodes:**
  - The classes are all the held-out signs the query signer recorded: about 14 per episode, so chance is about 11%.
  - There are 20 random draws per signer and setting, and both encoders get the same draws.
- **Two enrolment settings:**
  - *same signer:* prototypes from k of the query signer's own other clips, as in the app. This stops at k = 3, because a signer has only 3–4 clips of a sign in INCLUDE.
  - *other signers:* prototypes from other signers' clips.
- **95% confidence intervals:** bootstrap over query signers.

![Few-shot accuracy on new signs vs. enrolment clips per sign](assets/few_shot.png)

| Enrolment | k | From scratch | ASL-pretrained | ASL − scratch, points (95% CI) |
|---|---|---|---|---|
| Same signer | 1 | 96.7% | 97.6% | +0.9 (−0.05 to +1.5) |
| Same signer | 3 | 99.5% | 99.6% | +0.1 (−0.1 to +0.6) |
| Other signers | 1 | 78.4% | 77.6% | −0.8 (−3.8 to +1.8) |
| Other signers | 3 | 86.9% | 87.5% | +0.6 (−2.2 to +2.9) |
| Other signers | 5 | 88.3% | 88.5% | +0.2 (−2.7 to +2.5) |

Source: [`experiments/few_shot_results.json`](experiments/few_shot_results.json).
- The other-signer rows use all of the query signer's clips as queries (setting `cross`).
- The `matched` setting classifies the same smaller query set both ways. Its other-signer numbers are within 2 points of these.

- **Prototypes work for signs the encoder never saw.** With prototypes from other signers' clips, accuracy is 78% with 1 clip per sign and 87–88% with 3–5.
- **Same-signer enrolment is near-perfect: 97% with 1 clip, 99.5% with 3.** Treat this as an upper bound. INCLUDE records a signer's repetitions of a sign back to back, in the same session, clothes and position, so the enrolment and query clips are near-duplicates. A user who enrols a sign at one moment and uses it later will vary more.
- **The 19–20-point gap between same-signer and other-signer enrolment** at k = 1 shows that a 1-clip prototype captures a lot about the person, not just the sign.
- **ASL pretraining does not improve the embeddings for new signs.**
  - Every difference is within ±1 point, and every 95% CI includes 0.
  - Pretraining helps the *classifier* when ISL data is scarce (transfer experiment).
  - But once the encoder is fine-tuned on about 220 ISL signs, it embeds a new sign about as well with or without ASL pretraining.
- **Caveats:**
  - The episodes are about 14-way, while in the app a custom sign competes with the 262 built-in signs.
  - Each encoder was trained with one seed.

### Final demo model

The demo model uses the best recipe from above: ASL-pretrained, with the no-sign class (rest and transitions), trained on **all 4,284 clips of all signers**. That is 262 signs plus no sign, with 857 no-sign samples ([`experiments/final_model.py`](experiments/final_model.py)).

- **Fixed epoch count:**
  - No signer is left over for early stopping, so training stops after a fixed **126 epochs**.
  - That is the median best epoch of the same recipe in 5-fold CV (152, 161, 122, 88, 126; runs `democv_f*`).
  - Training took 7.7 minutes.
- **Expected accuracy:**
  - The final model has no test set of its own. The CV runs of the same recipe score **79.5% top-1 on unseen signers** (clip level, 4,276 clips; `democv` in [`open_set_results.json`](experiments/open_set_results.json)).
  - That is on par with the transfer experiment's 78.8% without a no-sign class (3-seed mean), so the extra class costs nothing measurable.
  - In the sliding-window test, the same recipe with centroid cosine and smoothing answers 12.1% of transition windows with a sign and detects 76.4% of known signs.
- **Rejection thresholds for the demo:**
  - Each CV fold sets its own threshold on validation. The demo uses the median over the 5 folds: max softmax 0.187, centroid cosine 0.418 ([`experiments/final_isl_demo/demo_config.json`](experiments/final_isl_demo/demo_config.json)).
  - The per-fold values are close (centroid cosine 0.410–0.437), so the median should transfer to the final model reasonably well.
  - The final model's centroids are computed from its own training clips by `src/export_onnx.py`.

### Browser demo

[`web/`](web/) is a static page: webcam → MediaPipe Holistic → sliding window → the same preprocessing as Python → the Transformer in ONNX Runtime Web. Nothing leaves the browser.

- **Live logic** ([`web/js/live.js`](web/js/live.js)): landmark frames are resampled onto a 25 fps grid, so a window is always 64 frames (2.56 s), exactly the windows of the sliding-window test above, whatever the camera's frame rate. A window is evaluated every 0.16 s. No raised wrist → the model does not run. "No sign" output → silent. Otherwise the sign is shown if its embedding has cosine ≥ 0.418 to the nearest sign centroid and the same answer holds for 3 windows in a row. The page shows the top-3 classes, frames per second, and MediaPipe and model latency.
- **Teach a new sign:** the user records 3 examples. The mean of their embeddings is the sign's prototype, stored only in the browser (`localStorage`, tied to the model file's hash). A taught sign is shown when its prototype is closer than every built-in centroid and passes the same threshold. The no-sign head and the smoothing still apply.
- **Camera handling:** the aspect-ratio correction uses the camera's actual frame size (`videoWidth` × `videoHeight`). Only the preview is mirrored (CSS). MediaPipe receives the unmirrored frames, like the INCLUDE videos.

Every step was checked against the Python pipeline:

| Check | Result | Source |
|---|---|---|
| MediaPipe in the browser ([`@mediapipe/tasks-vision` 0.10.21](https://www.npmjs.com/package/@mediapipe/tasks-vision), `HolisticLandmarker`, model `holistic_landmarker/float16/1`) vs. the legacy `solutions.holistic` graph used for training, same 300 unseen-signer test videos | top-1 **83.7% vs 82.3%** (14 vs 10 discordant clips, exact McNemar p = 0.54); hands differ by < 0.01 shoulder widths, pose by 0.08; no left/right swap | [`mediapipe_backends.json`](experiments/mediapipe_backends.json) |
| ONNX (opset 17, 5.5 MB fp32) vs. PyTorch, 512 clips (487 padded) | max logit difference 6.7e-6, top-1 agreement 100% | [`model_config.json`](web/model/model_config.json) |
| JS preprocessing, gate, decision rule and smoothing vs. Python (Node) | features within 1e-4 on synthetic edge cases and real clips; identical decisions | [`tests/test_js_parity.py`](tests/test_js_parity.py) |
| Whole page in headless Edge, 6 INCLUDE clips as a fake 960×540 webcam | real frame size used; preview mirrored, MediaPipe frames not; left hand at the pose's left wrist in 100% of frames; all 6 signs recognised | [`tests/e2e/demo_e2e.mjs`](tests/e2e/demo_e2e.mjs) |

The Python Tasks API in mediapipe 0.10.21 aborts the process when a hand is not detected (it reads an empty output packet). `src/data/landmarks.py` patches the result builder; the JS API is not affected.

In the headless run the model took about 7–9 ms per window. MediaPipe took about 30 ms per frame on software-emulated WebGL. That is not representative of a real browser.

**Informal check on a real webcam (by the author, not a measurement):** the page ran in a normal browser on a laptop webcam. "Teach a new sign" worked with the author's own gestures: three recordings, then live recognition. The FPS and latency counters looked fine during use. **No figures were recorded**, so none are reported here. **The built-in ISL signs were not tested live**, because the author does not know ISL. Their accuracy figures come only from the offline evaluations above.

**Run it locally:**

```bash
python -m src.export_onnx          # writes web/model/ (ONNX, centroids, config) and checks parity
cd web && python -m http.server 8765 --bind 127.0.0.1
# open http://127.0.0.1:8765 (camera access needs localhost or https)
```

The model files in `web/model/` are committed, so the page runs straight from a clone. The live demo is deployed to GitHub Pages from `web/` by [`.github/workflows/pages.yml`](.github/workflows/pages.yml) on every push that changes it. Their attributions are in [Licences](#licences).

### Robustness (offline, INCLUDE)

How the demo recipe copes with a left-handed signer, missing hands and a slow camera ([`experiments/robustness.py`](experiments/robustness.py)). The models are the 5 `democv` runs, each scored on its fold's unseen test signers: 4,276 clips of 260 signs. The clean score reproduces the 79.5% above exactly. Each perturbation is applied to the raw landmarks, as MediaPipe would have produced them, and the clip then goes through the unchanged preprocessing.

- **Mirror:** x is negated and left and right are swapped in hands, pose and face. A left-handed signer looks like this.
- **Hand flicker:** each hand disappears in p% of the frames where it was detected.
- **Hand gap:** each hand vanishes for one stretch of 25% or 50% of the clip.
- **One hand missing:** a hand is never detected; its pose wrist and elbow remain.
- **Frame rate:** the clip is re-sampled as a slower camera would see it (the nearest frame at each tick). It is then either interpolated back onto a 25 fps grid, as the browser does, or fed in at its true rate.

Random conditions use 3 seeds; the table gives the mean and, in brackets, the range. McNemar p compares each condition with the clean result on the same clips (seed 0).

| Condition | Top-1 % | Change (points) | McNemar p | One-handed signs | Two-handed signs |
|---|---|---|---|---|---|
| clean | 79.5 | – | – | 76.4 | 81.7 |
| mirror (left-handed signer) | 79.7 | +0.2 | 0.48 | 76.6 | 81.9 |
| hand flicker 10% of frames | 79.4 (79.3–79.4) | -0.2 | 0.69 | 75.7 | 82.0 |
| hand flicker 25% of frames | 79.1 (78.8–79.2) | -0.4 | 0.50 | 75.6 | 81.5 |
| hand flicker 50% of frames | 76.1 (76.0–76.3) | -3.4 | < 1e-10 | 72.1 | 79.1 |
| hand gap 25% of the clip | 73.4 (72.7–74.0) | -6.2 | < 1e-10 | 67.7 | 77.3 |
| hand gap 50% of the clip | 43.7 (42.6–44.4) | -35.8 | < 1e-10 | 35.6 | 49.5 |
| no dominant hand (right_hand removed) | 37.9 | -41.6 | < 1e-10 | 4.0 | 61.9 |
| no non-dominant hand (left_hand removed) | 70.0 | -9.5 | < 1e-10 | 64.9 | 73.7 |
| 20 fps, demo (interpolated to 25) | 78.2 | -1.3 | 1e-04 | 75.1 | 80.5 |
| 15 fps, demo (interpolated to 25) | 77.2 | -2.3 | 8e-10 | 74.0 | 79.5 |
| 12.5 fps, demo (interpolated to 25) | 77.3 | -2.2 | 1e-08 | 73.4 | 80.1 |
| 10 fps, demo (interpolated to 25) | 75.9 | -3.6 | < 1e-10 | 72.4 | 78.4 |
| 7.5 fps, demo (interpolated to 25) | 73.8 | -5.7 | < 1e-10 | 70.4 | 76.3 |
| 20 fps, direct | 78.8 | -0.7 | 0.03 | 76.0 | 80.8 |
| 15 fps, direct | 74.3 | -5.2 | < 1e-10 | 71.2 | 76.5 |
| 12.5 fps, direct | 62.3 | -17.3 | < 1e-10 | 59.7 | 64.1 |
| 10 fps, direct | 31.4 | -48.1 | < 1e-10 | 30.4 | 32.2 |
| 7.5 fps, direct | 5.5 | -74.0 | < 1e-10 | 5.1 | 5.8 |

![Accuracy vs camera frame rate](assets/robustness_fps.png)

- **Left-handed signers:** no measurable cost (79.7% vs 79.5%, p = 0.48). The flip augmentation (p = 0.5 in training) does its job.
- **Detection flicker** up to 25% of frames costs nothing measurable; 50% costs 3.4 points. **Longer gaps hurt more:** losing each hand for a quarter of the clip costs 6.2 points, and for half of it 35.8. The training augmentation blanks a hand for up to 40% of a clip, but only in 20% of the clips.
- **One hand missing:** without the dominant hand (MediaPipe's `right_hand` in INCLUDE), one-handed signs drop to 4.0% (chance is 0.4%), as expected: that hand is the sign. Two-handed signs keep 61.9%. Without the non-dominant hand, accuracy falls 9.5 points. One-handed signs also lose 11.5 points there, so the "resting" hand still carries information. The labels are derived per sign (see [Derived labels](#derived-labels)); this is an observation, not an explanation.
- **Slow cameras:** resampling onto the 25 fps grid, as the browser does, keeps accuracy within 2.3 points down to 12.5 fps and within 5.7 points at 7.5 fps. Feeding the frames at their own rate collapses below 15 fps (31.4% at 10 fps): the model was fine-tuned on 25 fps clips (±25% from speed augmentation), so fewer, sparser frames look like a different, faster sign. This confirms the demo's design choice.
- **Not measured here:** the gap between INCLUDE's lab recordings and real webcam use (other cameras, lighting, backgrounds, framing, people). That needs labelled recordings of new signers, which this project does not have (see [Limitations](#limitations)).

## Setup

Requires Python 3.10 or 3.11. Tested on Windows 11 with an RTX 4060 Laptop GPU (8 GB) and CUDA 12.6 PyTorch.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # exact versions: requirements-lock.txt
python scripts/check_env.py       # verifies PyTorch/CUDA and MediaPipe Holistic
pytest
```

**Version pinning:** `mediapipe==0.10.21` is pinned on purpose: INCLUDE is extracted with it, and the browser demo uses the same release (`@mediapipe/tasks-vision@0.10.21`; the landmark agreement is measured in [Browser demo](#browser-demo)). All sources share the same Holistic landmark layout (543 points: face 468, left hand 21, pose 33, right hand 21). The Kaggle ASL landmarks were made with an older release, 0.9.0.1 (see [Limitations](#limitations)). The pin requires `numpy<2`, which in turn caps `pandas` and `pyarrow` (see comments in `requirements.txt`).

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
# full INCLUDE (official split, then signer-independent CV)
python -m src.train --model gru --subset include --run-name gru_include && python -m src.evaluate --run gru_include --split test
python -m src.train --model transformer --subset include --run-name transformer_include && python -m src.evaluate --run transformer_include --split test
python scripts/derive_handedness.py --subset include
python scripts/cluster_signers.py cluster --subset include          # outfits for all 4,284 videos
python scripts/cluster_signers.py seed --subset include --from include50   # inherit reviewed IDs
python scripts/cluster_signers.py apply --subset include            # after reviewing the uncertain outfits
python scripts/make_signer_folds.py --subset include
python experiments/signer_cv.py --subset include --models gru transformer  # ~1.5 h of training on an RTX 4060 Laptop
python experiments/signer_cv.py --subset include --models transformer --trim-idle
# ASL pretraining, then the transfer experiment (resumable; rerun the same command after a stop)
python -m src.train --dataset google_asl --model transformer --train-config pretrain --run-name transformer_asl_pretrain
python experiments/transfer.py --dry-run                 # lists the 115 runs (~10 h at most on an RTX 4060 Laptop)
python experiments/transfer.py
python experiments/transfer_report.py                   # table, plot, McNemar tests, breakdowns
# open-set, few-shot and the final demo model (~1.5 h of training; resumable)
python scripts/make_fewshot_split.py --subset include --num-signs 40   # frozen holdout (committed)
python scripts/find_idle_segments.py                    # rest segments per clip -> experiments/idle_segments_include.csv
python experiments/openset_runs.py                      # 15 runs: scratch/ASL without the 40 held-out signs + demo recipe CV
python experiments/open_set.py                          # clip-level open-set results + trade-off plot
python experiments/stream_eval.py                       # sliding-window test
python experiments/few_shot.py                          # prototype episodes, scratch vs. ASL
python experiments/final_model.py                       # ASL-pretrained, all signers, fixed 126 epochs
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
  - **Full INCLUDE** ([`experiments/handedness_include.csv`](experiments/handedness_include.csv)): 153 two-handed and 109 one-handed signs, 241 of 262 unanimous. Labels are stable from 0.10 to 0.15; 1 sign flips at 0.05 and 0.20, and 5 or more at 0.25 and above (e.g. `son`, `grandfather`), so the 0.15 threshold sits in the stable range. All 1,799 one-handed videos are signed with the right hand.
- **Few-shot holdout:** signs stratified by handedness, seed 42, frozen before any run that uses them:
  - INCLUDE-50: 10 signs ([`experiments/fewshot_holdout_include50.json`](experiments/fewshot_holdout_include50.json));
  - full INCLUDE: 40 signs ([`experiments/fewshot_holdout_include.json`](experiments/fewshot_holdout_include.json)).

  Only the open-set and few-shot models are trained without them; headline models and the demo model use all signs.

### Datasets

- **INCLUDE** (ISL, AI4Bharat / IIT Madras, CC BY 4.0): the primary dataset.
- **Google Isolated Sign Language Recognition** (`asl-signs`, Kaggle): ASL, used for pretraining only. Its landmark layout was checked against a real file and matches ours (face, left hand, pose, right hand; 468 face points). All 94,477 clips parse with our reader ([`scripts/index_asl.py`](scripts/index_asl.py)).

### Matching the ASL data to INCLUDE

The ASL files are landmarks only, so the facts below were measured from the landmarks ([`experiments/asl_distribution.py`](experiments/asl_distribution.py), results in [`experiments/asl_distribution/summary.json`](experiments/asl_distribution/summary.json)):

- **Frame rate of INCLUDE:** 25.000 fps, constant, in all 4,284 videos, read from the MP4/MOV container headers ([`scripts/probe_video_timing.py`](scripts/probe_video_timing.py)). Clips last 2.57 s on average.
- **Aspect ratio of the ASL videos:** the frame size is not stored, but MediaPipe divides x by the width and y by the height, so a wrong ratio stretches every body. A palm bone has a fixed length, and its apparent length stays constant while the hand rotates only for the true ratio. Validated on INCLUDE (known 16:9, which the method reads within −2% to +11% depending on the bone; that bias is divided out), it gives **0.748 for ASL, i.e. 3:4 portrait**. That matches the 1944×2592 phone recordings reported for PopSign, the source of this data. Body-proportion checks agree roughly (0.68–0.90).
- **Dominant hand:** INCLUDE's dominant hand is MediaPipe's `right_hand` (it travels further in 87% of clips). In the ASL phone videos the non-dominant hand usually hangs below the frame, so the dominant hand is the one detected more often. **9 of 21 participants are left-dominant**, and one (P15) switches hands from clip to clip, so mirroring (with the left/right swap) is decided **per clip**: 39,931 of 94,477 clips (42%) are mirrored.
  - *Checked after a red flag* ([`experiments/asl_mirror_check.py`](experiments/asl_mirror_check.py), [`asl_mirror_check.json`](experiments/asl_mirror_check.json)): in an interrupted pretraining run, the 48 validation clips the rule mirrored scored 4.2% top-1 against 53.4% for the rest. Mirroring was not the cause: the same clips score 4.2% unmirrored too, because training flips every clip with probability 0.5. Hand labels are swapped correctly: after mirroring, the `right_hand` slot sits at the same place relative to the body as in INCLUDE (normalised x −0.51 vs −0.51, 100% on the correct side). These 48 are short (median 11 frames vs 35), and only the participant's usual non-signing hand is tracked; unmirrored clips with the usual hand barely detected also score just 18.5%. In training, clips that go against their participant's majority are full quality (median 21–40 frames, the active hand detected in 71–86% of frames, the other wrist outside the image). So these participants really sign some clips with the other hand, and per-clip mirroring puts the signing hand in the dominant slot. The rule was kept unchanged.
- **Frame rate of the ASL videos:** not identifiable from landmarks. **30 fps is assumed** (the phone camera default). It only scales the velocity features, and the speed augmentation already covers 24–37 fps.
- **Clip length:** ASL clips are short (median 22 frames) and already trimmed to the sign: 99.8% start with a hand raised. INCLUDE clips (median 62 frames) start and end at rest; **39% of INCLUDE frames are idle**. The median active segment is 37 frames (1.48 s). A frame counts as active when a wrist is above 1.35 shoulder widths below the shoulder line, a threshold calibrated on INCLUDE rest frames versus mid-clip frames (2.6% balanced error).

## Limitations

- **MediaPipe version of the ASL data.** The ASL pretraining data was extracted with MediaPipe Holistic **0.9.0.1**, as stated on the [Kaggle competition data page](https://www.kaggle.com/competitions/asl-signs/data). Our INCLUDE extraction and the browser demo use **0.10.21**. The raw ASL videos are not available to re-extract with 0.10.21, so pretraining and fine-tuning data may differ slightly in landmark behaviour (for example detection rates or jitter), even though the landmark layout is identical (checked on real files). The transfer experiment measures pretraining's net benefit with this mismatch included.
- **ASL frame rate is assumed** (30 fps), not measured; see [Matching the ASL data to INCLUDE](#matching-the-asl-data-to-include).
- **Low-data results use a full-size validation set** for early stopping (about 970 clips), which a real user with a few clips per sign would not have. The scratch vs. pretrained comparison is fair, but absolute few-clip accuracies are optimistic.
- **Most results outside the transfer experiment are single-seed**, including open-set and few-shot. Seed-to-seed spread is about ±1 point (transfer experiment, 3 seeds).
- **Open-set:** the model still fires on most signs outside its vocabulary (71% in the sliding-window test), and false triggers were measured on joined INCLUDE clips with short pauses, not on real webcam use.
- **Few-shot same-signer accuracy is optimistic:** INCLUDE repetitions of a sign by one signer are recorded back to back, so they are near-duplicates.
- **Taught signs in the demo** use a decision rule (beat every built-in centroid, then the threshold) that has not been evaluated offline. The few-shot numbers above measure classification among new signs only.
- **The live demo has only been tried informally on a real webcam** (see [Browser demo](#browser-demo)). No live latency or FPS figures were recorded, and no built-in ISL sign was tested live by a signer. The offline [robustness report](#robustness-offline-include) covers mirroring, missing hands and frame rate on INCLUDE only.
- **The lab-to-webcam gap is not measured.** All accuracy figures come from INCLUDE recordings (one camera setup, plain backgrounds, a few dozen signers). Measuring the gap would need labelled webcam recordings of new ISL signers, which this project does not have; the author does not sign ISL. Expect lower accuracy in real use than the INCLUDE numbers suggest.
- Isolated signs only, limited vocabulary and signers, sensitivity to camera angle and lighting. Not a substitute for interpreters.

## Licences

- **This repository's code and the trained model weights** (`web/model/`) are released under the [MIT licence](LICENSE).
- **The datasets are not covered by the MIT licence.** They keep their own licences (CC BY 4.0, details below), and none of their content is included here. Anyone reusing the weights must also give the dataset attributions below.

- **INCLUDE:** [Creative Commons Attribution 4.0](https://zenodo.org/records/4010759) (Zenodo record 4010759). Sridhar, Ganesan, Kumar and Khapra, *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition*, ACM Multimedia 2020, [doi:10.1145/3394171.3413528](https://doi.org/10.1145/3394171.3413528).
- **Google Isolated Sign Language Recognition (Kaggle `asl-signs`):** "Google - Isolated Sign Language Recognition", Google, Kaggle, 2023, <https://www.kaggle.com/competitions/asl-signs>, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Section 7 ("Competition Data") of the competition rules allows using the data for any purpose, commercial or non-commercial, including academic research and education. The same section forbids publishing or redistributing the data itself.
  - **Changes made:** the landmarks were preprocessed (subset, normalisation, mirroring of left-dominant clips; see [Matching the ASL data to INCLUDE](#matching-the-asl-data-to-include)) and used only to pretrain the Transformer. The published demo model (`web/model/`) was then fine-tuned on INCLUDE.
  - **Participants** are named by neutral labels P01–P21 (in ascending order of their Kaggle IDs), never by Kaggle ID. The mapping is kept only in the gitignored data folder (`data/landmarks/asl_signs/participant_labels.csv`, written by `scripts/index_asl.py`).
  - **What is NOT published:** none of the ASL data. No parquet files, landmarks, caches or samples are in this repository or the demo, and a test checks this ([`tests/test_publish_guard.py`](tests/test_publish_guard.py)). The repository contains only code and aggregate results computed from the data (accuracies, per-participant summary statistics). To reproduce, download the data from Kaggle yourself.
- **Published model weights** (`web/model/isl_transformer.onnx`, `centroids.bin`) are derived from both datasets above. Reusing them requires the attributions above (CC BY 4.0). See [`web/model/README.md`](web/model/README.md).
- **MediaPipe** (Google, Apache 2.0) and **ONNX Runtime Web** (Microsoft, MIT) are loaded from public CDNs at pinned versions; they are not bundled here.

## Related work

- **INCLUDE**, the ISL dataset used here (AI4Bharat / IIT Madras): Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, Mitesh Khapra. *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition.* ACM Multimedia 2020. [doi:10.1145/3394171.3413528](https://doi.org/10.1145/3394171.3413528).
- **CISLR**, a corpus for Indian Sign Language recognition: Abhinav Joshi, Ashwani Bhat, Pradeep S, Priya Gole, Shashwat Gupta, Shreyansh Agarwal, Ashutosh Modi. *CISLR: Corpus for Indian Sign Language Recognition.* In *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing* (EMNLP 2022), pages 10357–10366. [doi:10.18653/v1/2022.emnlp-main.707](https://doi.org/10.18653/v1/2022.emnlp-main.707).
- **FDMSE-ISL**, a larger ISL dataset available to researchers on request: Suvajit Patra, Arkadip Maitra, Megha Tiwari, K. Kumaran, Swathy Prabhu, Swami Punyeshwarananda, Soumitra Samanta. *Hierarchical Windowed Graph Attention Network and a Large Scale Dataset for Isolated Indian Sign Language Recognition.* arXiv:2407.14224, 2024. [arxiv.org/abs/2407.14224](https://arxiv.org/abs/2407.14224). This pipeline is dataset-agnostic, so it could be plugged in to scale up.

Data and tools:

- **Google Isolated Sign Language Recognition** (ASL pretraining data): Google, Kaggle, 2023, <https://www.kaggle.com/competitions/asl-signs>, CC BY 4.0 (see [Licences](#licences)).
- **MediaPipe** (landmark extraction, in Python and in the browser): Camillo Lugaresi, Jiuqiang Tang, Hadon Nash, Chris McClanahan, Esha Uboweja, Michael Hays, Fan Zhang, Chuo-Ling Chang, Ming Guang Yong, Juhyun Lee, Wan-Teh Chang, Wei Hua, Manfred Georg, Matthias Grundmann. *MediaPipe: A Framework for Building Perception Pipelines.* arXiv:1906.08172, 2019. [arxiv.org/abs/1906.08172](https://arxiv.org/abs/1906.08172).
