"""Train a sign classifier on INCLUDE (official or signer-independent split) or pretrain on
Google ASL. Never touches the test set.

Usage:
  python -m src.train --dataset google_asl --model transformer --train-config pretrain --run-name transformer_asl_pretrain
  python -m src.train --model gru --subset include50 --run-name gru_include50
  python -m src.train --model gru --subset include50 --exclude-holdout --run-name gru_include50_fewshot
  python -m src.train --model transformer --fold 0 --run-name transformer_include50_si_f0   # signer-independent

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
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.data.augmentation import Augmenter
from src.data.dataset import LandmarkDataset
from src.data.datasets.google_asl import asl_labels, load_google_asl
from src.data.datasets.include import include_labels, load_include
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
    args = parser.parse_args()

    data_cfg, model_cfg, train_cfg = load_config("data"), load_config("model"), load_config("train")
    if args.train_config:
        train_cfg = merge(train_cfg, load_config(args.train_config))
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
        train_ds = LandmarkDataset(load_include(args.subset, "train", labels, args.fold), pre, augmenter,
                                   seed=train_cfg["seed"])
        val_ds = LandmarkDataset(load_include(args.subset, "val", labels, args.fold), pre)
    print(f"data loaded in {(time.time() - t_load) / 60:.1f} min")
    print(f"{len(labels)} classes | train {len(train_ds)} | val {len(val_ds)} | features {pre.feature_dim} | {device}")

    g = torch.Generator().manual_seed(train_cfg["seed"])
    train_dl = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True, generator=g,
                          num_workers=train_cfg["num_workers"], drop_last=False)
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    model = build_model(args.model, model_cfg, pre.feature_dim, len(labels), pre.num_frames).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {n_params / 1e6:.2f}M parameters")

    opt_cfg = train_cfg["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt_cfg["lr"], weight_decay=opt_cfg["weight_decay"])
    steps_per_epoch = len(train_dl)
    total_steps = epochs * steps_per_epoch
    warmup_steps = train_cfg["scheduler"]["warmup_epochs"] * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: warmup_cosine(s, warmup_steps, total_steps))
    criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg["loss"]["label_smoothing"])

    ckpt_dir = REPO_ROOT / train_cfg["logging"]["checkpoint_dir"] / args.run_name
    exp_dir = REPO_ROOT / "experiments" / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(REPO_ROOT / train_cfg["logging"]["tensorboard_dir"] / args.run_name))

    best = {"top1": -1.0, "loss": float("inf"), "epoch": -1}
    patience = train_cfg["early_stopping_patience"]
    start_epoch, minutes_before = 1, 0.0
    last_path = ckpt_dir / "last.pt"
    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"--resume: {last_path} not found")
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state["labels"] != labels or state["train_cfg"] != train_cfg or state["model"] != args.model                 or state["preprocessing"] != data_cfg["preprocessing"]:
            raise ValueError("--resume: labels, model or configs differ from the interrupted run")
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
            print("that run had already finished; nothing to do")
            return
    t0 = time.time()
    epoch = start_epoch - 1
    finished = False
    for epoch in range(start_epoch, epochs + 1):
        model.train()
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
        val = evaluate_loader(model, val_dl, device, criterion)
        if epoch == start_epoch:
            sec = time.time() - t0
            print(f"first epoch took {sec:.0f} s -> at most {sec * (epochs - start_epoch + 1) / 3600:.1f} h "
                  f"for the remaining {epochs - start_epoch + 1} epochs "
                  f"(early stopping after {patience} epochs without improvement usually ends sooner)", flush=True)
        writer.add_scalars("loss", {"train": loss_sum / seen, "val": val["loss"]}, epoch)
        writer.add_scalars("top1", {"train": correct / seen, "val": val["top1"]}, epoch)
        writer.add_scalar("lr", scheduler.get_last_lr()[0], epoch)

        improved = val["top1"] > best["top1"] or (val["top1"] == best["top1"] and val["loss"] < best["loss"])
        if improved:
            best = {"top1": val["top1"], "top5": val["top5"], "loss": val["loss"], "epoch": epoch}
            torch.save({"model": args.model, "model_cfg": model_cfg[args.model], "state_dict": model.state_dict(),
                        "labels": labels, "dataset": args.dataset,
                        "subset": args.subset if args.dataset == "include" else None, "fold": args.fold, "excluded_signs": exclude or [],
                        "preprocessing": data_cfg["preprocessing"], "train_cfg": train_cfg, "epoch": epoch},
                       ckpt_dir / "best.pt")
        if epoch == 1 or epoch % 10 == 0 or improved:
            print(f"epoch {epoch:3d} | train loss {loss_sum / seen:.3f} acc {correct / seen:.3f} | "
                  f"val loss {val['loss']:.3f} top1 {val['top1']:.3f} top5 {val['top5']:.3f}"
                  f"{'  *best' if improved else ''}")
        finished = epoch - best["epoch"] >= patience or epoch == epochs
        # Full training state, written atomically (tmp file + rename) so a kill mid-write
        # cannot leave a corrupt last.pt.
        torch.save({"model": args.model, "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "best": best, "epoch": epoch, "finished": finished,
                    "labels": labels, "train_cfg": train_cfg, "preprocessing": data_cfg["preprocessing"],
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
        "excluded_signs": exclude or [], "train_clips": len(train_ds), "val_clips": len(val_ds),
        "parameters": n_params, "epochs_run": epoch, "best_epoch": best["epoch"],
        "best_val": {k: round(v, 4) for k, v in best.items() if k != "epoch"},
        "train_minutes": round(minutes_before + (time.time() - t0) / 60, 2), "seed": train_cfg["seed"],
        "resumed": args.resume,
        "train_config_override": args.train_config,
        "device": str(device), "torch": torch.__version__,
    }
    (exp_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
