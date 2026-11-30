"""Transfer experiment: from scratch vs ASL-pretrained, at k clips per sign.

Usage:
  python experiments/transfer.py --dry-run          # list the runs and the time estimate
  python experiments/transfer.py                    # run everything that is not done yet
  python experiments/transfer.py --seeds 42         # only one seed (e.g. a first pass)

Design (all fixed before any transfer run):
* Data: full INCLUDE, the frozen signer-independent folds (experiments/signer_folds_include.csv),
  idle-frame trimming on. Test = unseen signers, as in the 77.8% from-scratch result.
* k = 1, 3, 5 clips per sign, or all (~9.7 per sign; a fold's median is 7-11, so "10" would be
  almost the same as "all"). The k clips are drawn from the training folds only, nested
  (1 within 3 within 5) and decided by the seed alone, so both arms see the same clips.
* Two arms, same config (configs/transfer.yaml), same step budget, same early stopping:
  - scratch: random init.
  - asl: encoder from checkpoints/transformer_asl_pretrain/best.pt, new head; head only for
    the first 10% of epochs, then all layers with the encoder at 0.3x the LR.
* Validation (early stopping) uses the full val fold in both arms. That is generous in a
  low-data setting (a real 1-shot user would not have ~970 labelled val clips), but it is the
  same for both arms, so the comparison stays fair. Test is evaluated once per run.
* Seeds change the k-shot draw, the init of new layers, augmentation and batch order.

Each run is a normal src.train + src.evaluate call named transfer_<arm>_k<k>_s<seed>_f<fold>.
The scratch / all / seed-42 cell is exactly the existing transformer_include_trim_si_f<fold>
runs (same data, config and seed; min_steps does not apply to the full data), so those are
reused instead of trained again.

Resumable: finished runs (eval_test.json present) are skipped, and a run interrupted mid-way
continues from its last.pt with --resume. Ctrl+C at any time is safe; start the same command again.
Results: python experiments/transfer_report.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRETRAINED = "transformer_asl_pretrain"
# Measured on the RTX 4060 laptop GPU (2026-11-29): about 4.5 min for a 6,000-step k-shot run,
# about 7.5 min for an all-data run. Early stopping makes most runs shorter.
EST_MINUTES = {"k": 4.5, "all": 7.5}


def run_name(arm: str, shots: str, seed: int, fold: int) -> str:
    if arm == "scratch" and shots == "all" and seed == 42:
        return f"transformer_include_trim_si_f{fold}"
    return f"transfer_{arm}_k{shots}_s{seed}_f{fold}"


def train_cmd(arm: str, shots: str, seed: int, fold: int, run: str) -> list[str]:
    cmd = ["-m", "src.train", "--model", "transformer", "--subset", "include", "--fold", str(fold),
           "--trim-idle", "--train-config", "transfer", "--seed", str(seed), "--run-name", run]
    if shots != "all":
        cmd += ["--shots", shots]
    if arm == "asl":
        cmd += ["--init-from", PRETRAINED]
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", nargs="+", default=["scratch", "asl"], choices=["scratch", "asl"])
    parser.add_argument("--shots", nargs="+", default=["1", "3", "5", "all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--dry-run", action="store_true", help="list the runs still to do and the estimated time")
    args = parser.parse_args()
    if not (ROOT / "checkpoints" / PRETRAINED / "best.pt").exists():
        sys.exit(f"missing checkpoints/{PRETRAINED}/best.pt: run the ASL pretraining first (see README)")

    # Seed-major order: after the first seed finishes, a complete (one-seed) result already exists.
    plan = [(arm, k, seed, fold) for seed in args.seeds for k in args.shots for fold in args.folds for arm in args.arms]
    todo = [p for p in plan if not (ROOT / "experiments" / run_name(*p) / "eval_test.json").exists()]
    minutes = sum(EST_MINUTES["all" if k == "all" else "k"] for _, k, _, _ in todo)
    print(f"{len(plan)} runs planned, {len(plan) - len(todo)} done, {len(todo)} to do "
          f"(at most ~{minutes / 60:.1f} h on the RTX 4060; early stopping usually ends runs sooner)")
    if args.dry_run:
        for p in todo:
            print("  ", run_name(*p))
        return

    t0 = time.time()
    for i, (arm, k, seed, fold) in enumerate(todo, 1):
        run = run_name(arm, k, seed, fold)
        print(f"\n=== [{i}/{len(todo)}] {run}  ({(time.time() - t0) / 60:.0f} min elapsed) ===", flush=True)
        cmd = train_cmd(arm, k, seed, fold, run)
        if (ROOT / "checkpoints" / run / "last.pt").exists():
            cmd.append("--resume")  # interrupted earlier: continue, do not restart
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-m", "src.evaluate", "--run", run, "--split", "test"], cwd=ROOT, check=True)
    print(f"\nall done in {(time.time() - t0) / 60:.0f} min -> python experiments/transfer_report.py")


if __name__ == "__main__":
    main()
