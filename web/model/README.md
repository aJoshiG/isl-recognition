# Demo model files

| File | What it is |
|---|---|
| `isl_transformer.onnx` | Transformer sign classifier (262 INCLUDE signs + "no sign"), exported by `python -m src.export_onnx` from run `final_isl_demo`. Inputs `x [B, 64, 494]`, `mask [B, 64]`; outputs `logits`, unit `embedding [B, 192]`. |
| `centroids.bin` | `[262, 192]` float32: the mean embedding of each sign over the model's training clips (model outputs, not data). |
| `model_config.json` | Labels, preprocessing settings, decision thresholds, pinned MediaPipe version, export parity numbers. |

These files contain **no dataset content**: no videos, landmarks or samples.

## Licence

The weights are released under the repository's [MIT licence](../../LICENSE). The datasets they were trained on are NOT covered by it: they keep their CC BY 4.0 licences, so reuse also requires the attributions below.

## Attribution (required for reuse, CC BY 4.0)

The weights were derived from:

- **INCLUDE**: A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra, *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition*, ACM Multimedia 2020, doi:10.1145/3394171.3413528. Data: https://zenodo.org/records/4010759, CC BY 4.0. Used to fine-tune the model.
- **Google - Isolated Sign Language Recognition**: Google, Kaggle, 2023, https://www.kaggle.com/competitions/asl-signs, CC BY 4.0 (competition rules, section 7). Its landmarks were preprocessed and used only for pretraining. The data itself is not redistributed.

Changes: both datasets were reduced to MediaPipe landmark subsets, normalised and augmented for training; see the repository README.
