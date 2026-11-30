"""Train a sign classifier on INCLUDE (official or signer-independent split) or pretrain on
Google ASL. Never touches the test set.

Usage:
  python -m src.train --dataset google_asl --model transformer --train-config pretrain --run-name transformer_asl_pretrain
  python -m src.train --model gru --subset include50 --run-name gru_include50
  python -m src.train --model gru --subset include50 --exclude-holdout --run-name gru_include50_fewshot
  python -m src.train --model transformer --fold 0 --run-name transformer_include50_si_f0   # signer-independent
  # transfer experiment (normally launched by experiments/transfer.py):
  python -m src.train --model transformer --subset include --fold 0 --trim-idle --train-config transfer \
      --shots 3 --seed 1 --init-from transformer_asl_pretrain --run-name transfer_asl_k3_s1_f0

Writes:
  checkpoints/<run>/best.pt            best epoch by VALIDATION accuracy (gitignored)
  runs/<run>/                          TensorBoard logs (gitignored)
  experiments/<run>/train_summary.json small summary (committed)

Concepts:
* **Label smoothing:** the target is 0.9 on the true class (spread 0.1 elsewhere), not
  1.0. This discourages over-confident logits, which matters with ~14 clips per class.
* **AdamW:** Adam with weight decay applied directly to the weights, a strong default
  regulariser.
* **Warmup + cosine:** the learning rate ramps up for a few epochs (early large updates on random
  weights are unstable), then decays smoothly to ~0.
* **Early stopping:** stop when validation accuracy has not improved for ``patience`` epochs, and
  keep the best checkpoint. Test data plays no part in any of these choices.
* **Resume:** after every epoch the full training state (weights, optimiser, LR schedule,
  early-stopping state and every random-number generator) is written to
  ``checkpoints/<run>/last.pt``. ``--resume`` continues from it, so an interrupted run loses at
  most one epoch and continues exactly as it would have.
* **Transfer learning (``--init-from``):** the encoder starts from a pretrained run (ASL), and
  the head is new because the classes differ. Fine-tuning has two stages (often called LP-FT):
  first only the new head trains while the encoder is frozen, then everything trains with the
  encoder at a lower LR. Training the whole model with a random head straight away would send
  large, random gradients into the pretrained encoder and partly wipe out what it learned.
* **Minimum step budget (``min_steps``):** with 1 clip per sign an epoch is only 5 batches, so
  "200 epochs" would be far fewer updates than on the full data. When a config sets
  ``min_steps``, epochs, warmup and patience are stretched by the same factor. Both arms of the
  transfer experiment use the same rule, so neither gets more training.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from src.data.augmentation import Augmenter
from src.data.dataset import LandmarkDataset, few_shot_subset
from src.data.datasets.google_asl import asl_labels, load_google_asl
from src.data.datasets.include import include_labels, load_include, no_sign_records
from src.data.landmark_cache import LandmarkCache
from src.data.preprocessing import Preprocessor
from src.models.base import SignModel
from src.models.gru import GRUClassifier
from src.models.transformer import TransformerClassifier
from src.utils import REPO_ROOT, get_device, load_config, set_seed


def build_model(name: str, model_cfg: dict[str, Any], in_features: int, num_classes: int,
                max_frames: int = 64) -> SignModel:
    if name == "gru":
        return GRUClassifier(in_features, num_classes, **model_cfg["gru"])
    if name == "transformer":
        return TransformerClassifier(in_features, num_classes, max_frames=max_frames, **model_cfg["transformer"])
    raise ValueError(f"unknown model: {name}")


def merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict update: values in ``override`` win, nested dicts are merged."""
    out = dict(base)
    for k, v in override.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    """LR multiplier: linear warmup to 1, then cosine decay to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def load_pretrained_encoder(model: SignModel, run: str, model_name: str, model_cfg: dict[str, Any],
                            preprocessing: dict[str, Any]) -> None:
    """Copy every weight except the classifier head from ``checkpoints/<run>/best.pt``.

    Refuses a checkpoint whose model or preprocessing differs, because the encoder would then
    be fed inputs it was never trained on.
    """
    ckpt = torch.load(REPO_ROOT / "checkpoints" / run / "best.pt", map_location="cpu", weights_only=False)
    if ckpt["model"] != model_name or ckpt["model_cfg"] != model_cfg:
        raise ValueError(f"--init-from {run}: model/model_cfg differ from this run")
    if ckpt["preprocessing"] != preprocessing:
        raise ValueError(f"--init-from {run}: preprocessing differs from this run")
    encoder = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(encoder, strict=False)
    if unexpected or sorted(missing) != ["head.bias", "head.weight"]:
        raise ValueError(f"--init-from {run}: missing {missing}, unexpected {unexpected}")
    print(f"encoder initialised from {run} (epoch {ckpt['epoch']}, {len(ckpt['labels'])} classes); new head")


@torch.no_grad()
def evaluate_loader(model: SignModel, loader: DataLoader, device: torch.device,
                    criterion: nn.Module) -> dict[str, float]:
    model.eval()
    total, loss_sum, top1, top5 = 0, 0.0, 0, 0
    for x, mask, y in loader:
        x, mask, y = x.to(device), mask.to(device), y.to(device)
        logits = model(x, mask)
        loss_sum += criterion(logits, y).item() * len(y)
        k = min(5, logits.shape[1])
        topk = logits.topk(k, dim=1).indices
        top1 += (topk[:, 0] == y).sum().item()
        top5 += (topk == y[:, None]).any(1).sum().item()
        total += len(y)
    return {"loss": loss_sum / total, "top1": top1 / total, "top5": top5 / total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="gru")
    parser.add_argument("--dataset", default="include", choices=["include", "google_asl"])
    parser.add_argument("--train-config", default=None,
                        help="YAML in configs/ whose values override train.yaml (e.g. pretrain)")
    parser.add_argument("--subset", default="include50", choices=["include50", "include"])
    parser.add_argument("--exclude-holdout", action="store_true",
                        help="train WITHOUT the frozen few-shot holdout signs")
    parser.add_argument("--fold", type=int, default=None,
                        help="signer-independent fold k (test = fold k, val = fold k+1); default: official split")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=None, help="override train.yaml (e.g. for a smoke test)")
    parser.add_argument("--resume", action="store_true",
                        help="continue from checkpoints/<run>/last.pt (same command otherwise)")
    parser.add_argument("--stop-after", type=int, default=None,
                        help="stop after this many epochs in THIS session (resume later with --resume)")
    parser.add_argument("--trim-idle", action="store_true",
                        help="enable preprocessing.trim_idle (cut rest frames); saved in the checkpoint")
    parser.add_argument("--seed", type=int, default=None, help="override train.yaml seed (also picks the --shots clips)")
    parser.add_argument("--shots", type=int, default=None,
                        help="INCLUDE only: keep at most this many training clips per sign (val/test untouched)")
    parser.add_argument("--init-from", default=None,
                        help="run name whose best.pt encoder initialises this model (new head, two-stage fine-tuning)")
    parser.add_argument("--no-sign", action="store_true",
                        help="INCLUDE only: add the open-set 'no sign' class (rest frames and sign transitions; "
                             "configs/data.yaml open_set)")
    parser.add_argument("--all-data", action="store_true",
                        help="INCLUDE only: train on every clip of every signer, no validation (final demo model); "
                             "needs --fixed-epochs")
    parser.add_argument("--fixed-epochs", type=int, default=None,
                        help="stop after exactly this many epochs (the LR schedule still spans train.yaml's epochs, "
                             "as in the CV runs whose median best epoch it comes from); no early stopping")
    args = parser.parse_args()

    data_cfg, model_cfg, train_cfg = load_config("data"), load_config("model"), load_config("train")
    if args.train_config:
        train_cfg = merge(train_cfg, load_config(args.train_config))
    if args.seed is not None:
        train_cfg["seed"] = args.seed
    if args.dataset != "include" and (args.shots is not None or args.no_sign or args.all_data):
        raise ValueError("--shots, --no-sign and --all-data are only supported for INCLUDE")
    if args.all_data and (args.fold is not None or not args.fixed_epochs):
        raise ValueError("--all-data needs --fixed-epochs and no --fold (there is no validation set)")
    epochs = args.epochs or train_cfg["epochs"]
    if args.trim_idle:
        data_cfg["preprocessing"]["trim_idle"]["enabled"] = True
    set_seed(train_cfg["seed"])
    device = get_device(train_cfg["device"])

    exclude = None
    if args.exclude_holdout:
        exclude = data_cfg["splits"]["fewshot_holdout"][args.subset]["signs"]
    if args.fold is not None:
        # Signs that cannot be tested on unseen signers (only one signer) are left out of the
        # signer-independent experiment; see configs/data.yaml.
        si_exclude = data_cfg["splits"]["signer_independent"][args.subset].get("exclude_signs", [])
        exclude = sorted(set(exclude or []) | set(si_exclude)) or None
    pre = Preprocessor(data_cfg["preprocessing"])
    augmenter = Augmenter(train_cfg["augmentation"], pre.layout)
    t_load = time.time()
    if args.dataset == "google_asl":
        # Pretraining: 250 ASL signs; val = the frozen held-out participants. Uses the
        # selected-landmark cache when it exists (scripts/build_cache.py), else the parquet files.
        asl_cfg = data_cfg["datasets"]["google_asl"]
        labels = asl_labels(asl_cfg)
        cache_dir = REPO_ROOT / "data" / "cache" / "google_asl"
        cache = LandmarkCache(cache_dir) if (cache_dir / "meta.json").exists() else None
        # float16 in memory halves ~4.1 GiB to ~2 GiB; the rounding (~0.003 shoulder widths) is
        # far below MediaPipe's own jitter. Arithmetic still runs in float32.
        train_ds = LandmarkDataset(load_google_asl(asl_cfg, "train", labels), pre, augmenter,
                                   seed=train_cfg["seed"], cache=cache, store_dtype=np.float16)
        val_ds = LandmarkDataset(load_google_asl(asl_cfg, "val", labels), pre, cache=cache, store_dtype=np.float16)
    else:
        labels = include_labels(args.subset, exclude)
        if args.all_data:
            # Drop classes without a single clip (INCLUDE's `secondnumber`): a demo model should
            # not carry an output that was never trained.
            present = {r.label for r in load_include(args.subset, "all", labels)}
            empty = [n for i, n in enumerate(labels) if i not in present]
            exclude = sorted(set(exclude or []) | set(empty)) or None
            labels = include_labels(args.subset, exclude)
            print(f"all data: dropped classes without clips: {empty}")
        train_records = load_include(args.subset, "all" if args.all_data else "train", labels, args.fold)
        if args.shots is not None:
            train_records = few_shot_subset(train_records, args.shots, train_cfg["seed"])
        if args.no_sign:
            # Open-set "no sign" class (last index): rest frames and sign transitions cut from the
            # TRAINING clips (src/data/datasets/include.py no_sign_records). Validation stays
            # sign-only, so early stopping is judged exactly as in the earlier runs.
            ns_cfg = data_cfg["open_set"]["no_sign"]
            n = round(ns_cfg["train_fraction"] * len(train_records))
            ns_records, kinds = no_sign_records(train_records, len(labels), ns_cfg, data_cfg["preprocessing"],
                                                n=n, seed=train_cfg["seed"])
            print(f"no-sign class: {len(ns_records)} samples {dict(Counter(kinds))}")
            train_records = train_records + ns_records
            labels = labels + [ns_cfg["label"]]
        train_ds = LandmarkDataset(train_records, pre, augmenter, seed=train_cfg["seed"])
        val_ds = None if args.all_data else LandmarkDataset(load_include(args.subset, "val", labels, args.fold), pre)
    print(f"data loaded in {(time.time() - t_load) / 60:.1f} min")
    print(f"{len(labels)} classes | train {len(train_ds)} | val {len(val_ds) if val_ds else 0} | "
          f"features {pre.feature_dim} | {device}")

    g = torch.Generator().manual_seed(train_cfg["seed"])
    train_dl = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True, generator=g,
                          num_workers=train_cfg["num_workers"], drop_last=False)
    if val_ds is None:
        val_dl = None
    elif args.dataset == "include":
        # Val has no augmentation, so its features never change: build them once instead of every
        # epoch (identical numbers, and it matters for the many short transfer runs).
        xs, ms, ys = zip(*(val_ds[i] for i in range(len(val_ds))))
        val_dl = DataLoader(TensorDataset(torch.stack(xs), torch.stack(ms), torch.tensor(ys)), batch_size=256)
    else:
        val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    model = build_model(args.model, model_cfg, pre.feature_dim, len(labels), pre.num_frames).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {n_params / 1e6:.2f}M parameters")
    if args.init_from:
        load_pretrained_encoder(model, args.init_from, args.model, model_cfg[args.model], data_cfg["preprocessing"])

    steps_per_epoch = len(train_dl)
    patience = train_cfg["early_stopping_patience"]
    warmup_epochs: float = train_cfg["scheduler"]["warmup_epochs"]
    min_steps = train_cfg.get("min_steps")
    if min_steps and not args.epochs and epochs * steps_per_epoch < min_steps:
        stretch = min_steps / (epochs * steps_per_epoch)
        epochs, patience = math.ceil(epochs * stretch), math.ceil(patience * stretch)
        warmup_epochs *= stretch
        print(f"min_steps {min_steps}: {steps_per_epoch} steps/epoch -> {epochs} epochs, patience {patience}")
    total_steps = epochs * steps_per_epoch
    warmup_steps = round(warmup_epochs * steps_per_epoch)

    # Two parameter groups so the encoder can have its own LR schedule when fine-tuning.
    opt_cfg = train_cfg["optimizer"]
    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    encoder_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([{"params": encoder_params}, {"params": head_params}],
                                  lr=opt_cfg["lr"], weight_decay=opt_cfg["weight_decay"])
    head_epochs = 0
    encoder_scale = 1.0
    if args.init_from:
        ft = train_cfg["finetune"]
        head_epochs = max(1, round(ft["head_only_fraction"] * epochs))
        encoder_scale = ft["encoder_lr_scale"]
    head_steps = head_epochs * steps_per_epoch

    def encoder_lr(s: int) -> float:
        # Stage 1 (head only): 0. Stage 2: its own warmup + cosine over the remaining steps.
        if s < head_steps:
            return 0.0
        return encoder_scale * warmup_cosine(s - head_steps, warmup_steps, total_steps - head_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [encoder_lr, lambda s: warmup_cosine(s, warmup_steps, total_steps)])
    if head_epochs:
        print(f"fine-tuning: head only for {head_epochs} epochs, then all layers (encoder LR x{encoder_scale})")
    criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg["loss"]["label_smoothing"])
    stop_epoch = args.fixed_epochs or epochs
    if stop_epoch > epochs:
        raise ValueError(f"--fixed-epochs {stop_epoch} exceeds the schedule length {epochs}")
    if args.fixed_epochs:
        patience = stop_epoch + 1  # no early stopping
    run_args = {"dataset": args.dataset, "subset": args.subset, "fold": args.fold, "shots": args.shots,
                "init_from": args.init_from, "exclude": exclude, "epochs": epochs, "no_sign": args.no_sign,
                "all_data": args.all_data, "fixed_epochs": args.fixed_epochs}

    ckpt_dir = REPO_ROOT / train_cfg["logging"]["checkpoint_dir"] / args.run_name
    exp_dir = REPO_ROOT / "experiments" / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(REPO_ROOT / train_cfg["logging"]["tensorboard_dir"] / args.run_name))

    best = {"top1": -1.0, "loss": float("inf"), "epoch": -1}
    start_epoch, minutes_before = 1, 0.0
    last_path = ckpt_dir / "last.pt"
    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"--resume: {last_path} not found")
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state["labels"] != labels or state["train_cfg"] != train_cfg or state["model"] != args.model                 or state["preprocessing"] != data_cfg["preprocessing"] or state.get("run_args") != run_args:
            raise ValueError("--resume: labels, model, configs or run arguments differ from the interrupted run")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best, start_epoch, minutes_before = state["best"], state["epoch"] + 1, state["train_minutes"]
        train_ds.rng.bit_generator.state = state["rng"]["dataset"]
        g.set_state(state["rng"]["loader"].cpu())
        torch.set_rng_state(state["rng"]["torch"].cpu())
        if torch.cuda.is_available() and state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in state["rng"]["cuda"]])
        print(f"resumed after epoch {state['epoch']} (best val top1 {best['top1']:.3f} at epoch {best['epoch']})")
        if state.get("finished"):
            print("that run had already finished; only rewriting its summary")
            start_epoch = stop_epoch + 1
    t0 = time.time()
    epoch = state["epoch"] if args.resume else 0
    finished = False
    for epoch in range(start_epoch, stop_epoch + 1):
        model.train()
        # Fine-tuning stage 1 freezes the encoder (no gradients, so AdamW leaves it untouched).
        encoder_trainable = epoch > head_epochs
        for p in encoder_params:
            p.requires_grad_(encoder_trainable)
        seen, loss_sum, correct = 0, 0.0, 0
        for x, mask, y in train_dl:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            logits = model(x, mask)
            loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        if val_dl is not None:
            val = evaluate_loader(model, val_dl, device, criterion)
        else:  # no validation set: the final epoch is the model
            val = {"loss": float("nan"), "top1": float(epoch == stop_epoch), "top5": float("nan")}
        if epoch == start_epoch:
            sec = time.time() - t0
            print(f"first epoch took {sec:.0f} s -> at most {sec * (epochs - start_epoch + 1) / 3600:.1f} h "
                  f"for the remaining {stop_epoch - start_epoch + 1} epochs "
                  f"(early stopping after {patience} epochs without improvement usually ends sooner)", flush=True)
        writer.add_scalars("loss", {"train": loss_sum / seen, **({"val": val["loss"]} if val_dl else {})}, epoch)
        writer.add_scalars("top1", {"train": correct / seen, **({"val": val["top1"]} if val_dl else {})}, epoch)
        lr_encoder, lr_head = scheduler.get_last_lr()
        writer.add_scalars("lr", {"encoder": lr_encoder, "head": lr_head}, epoch)

        improved = val["top1"] > best["top1"] or (val["top1"] == best["top1"] and val["loss"] < best["loss"])
        if improved:
            best = {"top1": val["top1"], "top5": val["top5"], "loss": val["loss"], "epoch": epoch}
            torch.save({"model": args.model, "model_cfg": model_cfg[args.model], "state_dict": model.state_dict(),
                        "labels": labels, "dataset": args.dataset,
                        "subset": args.subset if args.dataset == "include" else None, "fold": args.fold, "excluded_signs": exclude or [],
                        "preprocessing": data_cfg["preprocessing"], "train_cfg": train_cfg, "epoch": epoch,
                        "shots": args.shots, "init_from": args.init_from, "no_sign": args.no_sign,
                        "all_data": args.all_data},
                       ckpt_dir / "best.pt")
        if epoch == 1 or epoch % 10 == 0 or improved:
            val_text = (f" | val loss {val['loss']:.3f} top1 {val['top1']:.3f} top5 {val['top5']:.3f}"
                        f"{'  *best' if improved else ''}") if val_dl is not None else ""
            print(f"epoch {epoch:3d} | train loss {loss_sum / seen:.3f} acc {correct / seen:.3f}{val_text}")
        finished = epoch - best["epoch"] >= patience or epoch == stop_epoch
        # Full training state, written atomically (tmp file + rename) so a kill mid-write
        # cannot leave a corrupt last.pt.
        torch.save({"model": args.model, "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "best": best, "epoch": epoch, "finished": finished,
                    "labels": labels, "train_cfg": train_cfg, "preprocessing": data_cfg["preprocessing"],
                    "run_args": run_args,
                    "train_minutes": minutes_before + (time.time() - t0) / 60,
                    "rng": {"dataset": train_ds.rng.bit_generator.state, "loader": g.get_state(),
                            "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}},
                   ckpt_dir / "last.tmp.pt")
        (ckpt_dir / "last.tmp.pt").replace(last_path)
        if epoch - best["epoch"] >= patience:
            print(f"early stopping at epoch {epoch} (no val improvement for {patience} epochs)")
            break
        if args.stop_after and epoch - start_epoch + 1 >= args.stop_after and not finished:
            print(f"stopping after epoch {epoch} as requested; continue with --resume")
            writer.close()
            return
    writer.close()

    summary = {
        "run": args.run_name, "model": args.model, "dataset": args.dataset,
        "subset": args.subset if args.dataset == "include" else None, "fold": args.fold, "num_classes": len(labels),
        "excluded_signs": exclude or [], "train_clips": len(train_ds), "val_clips": len(val_ds) if val_ds else 0,
        "parameters": n_params, "epochs_run": epoch, "best_epoch": best["epoch"],
        "best_val": {k: round(v, 4) for k, v in best.items() if k != "epoch"} if val_dl is not None else None,
        "train_minutes": round(minutes_before + (time.time() - t0) / 60, 2), "seed": train_cfg["seed"],
        "resumed": args.resume,
        "train_config_override": args.train_config,
        "shots": args.shots, "init_from": args.init_from, "max_epochs": epochs, "patience": patience,
        "head_only_epochs": head_epochs, "no_sign": args.no_sign, "all_data": args.all_data,
        "fixed_epochs": args.fixed_epochs,
        "no_sign_train_clips": sum(r.frames is not None for r in train_ds.records) if args.dataset == "include" else 0,
        "device": str(device), "torch": torch.__version__,
    }
    (exp_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
