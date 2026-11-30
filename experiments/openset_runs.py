"""Train the models for roadmap steps 1-3 (open-set, few-shot, final demo model).

Usage:
  python experiments/openset_runs.py --dry-run           # list the runs still to do + time estimate
  python experiments/openset_runs.py                     # groups "holdout" and "democv"
  python experiments/openset_runs.py --groups holdout --folds 0

Two groups of signer-independent CV runs (full INCLUDE, the frozen 5 signer folds, trimming on,
configs/transfer.yaml, seed 42), each with the open-set "no sign" class (rest frames AND sign
transitions, configs/data.yaml open_set.no_sign). Evaluated afterwards by experiments/open_set.py
(clip level), experiments/stream_eval.py (sliding window over continuous recordings) and
experiments/few_shot.py. The fold-0 runs of the earlier rest-only design are kept as
openset_idleonly_<arm>_f0 for comparison.

* ``holdout``: ``openset_<arm>_f<k>``, arm = scratch | asl. Trained WITHOUT the 40 frozen
  held-out signs (configs/data.yaml fewshot_holdout.include). Those signs are the "unknown
  signs" of the open-set evaluation (experiments/open_set.py) and the novel signs of the
  few-shot evaluation (experiments/few_shot.py). Scratch vs ASL-pretrained, so both
  evaluations compare the two encoders.
* ``democv``: ``democv_f<k>``: exactly the final demo model's recipe (ASL-pretrained, ALL
  signs, no-sign class) under signer CV. It gives (a) the demo recipe's accuracy on unseen
  signers, (b) the rejection threshold for the demo (tuned on each fold's validation signers),
  and (c) the median best epoch used to train the final model on all signers
  (experiments/final_model.py).

Each run is src.train + src.evaluate (closed-set test metrics on the known signs). Finished runs
are skipped, and an interrupted run continues from its last.pt.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRETRAINED = "transformer_asl_pretrain"
FOLDS = [0, 1, 2, 3, 4]
# Measured on the RTX 4060 laptop GPU (2026-11-30, transition no-sign design, ~2,570 training
# samples): openset_scratch_f0 5.9 min (200 epochs), openset_asl_f0 5.5 min (185 epochs).
EST_MINUTES = 6.5


def plan(groups: list[str], folds: list[int]) -> list[tuple[str, list[str]]]:
    runs = []
    for f in folds:
        if "holdout" in groups:
            for arm in ("scratch", "asl"):
                cmd = ["--exclude-holdout"] + (["--init-from", PRETRAINED] if arm == "asl" else [])
                runs.append((f"openset_{arm}_f{f}", ["--fold", str(f), *cmd]))
        if "democv" in groups:
            runs.append((f"democv_f{f}", ["--fold", str(f), "--init-from", PRETRAINED]))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", nargs="+", default=["holdout", "democv"], choices=["holdout", "democv"])
    parser.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    runs = plan(args.groups, args.folds)
    todo = [(r, c) for r, c in runs if not (ROOT / "experiments" / r / "eval_test.json").exists()]
    print(f"{len(runs)} runs planned, {len(runs) - len(todo)} done, {len(todo)} to do "
          f"(at most ~{len(todo) * EST_MINUTES / 60:.1f} h on the RTX 4060)")
    if args.dry_run:
        for r, _ in todo:
            print("  ", r)
        return
    t0 = time.time()
    for i, (run, extra) in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {run}  ({(time.time() - t0) / 60:.0f} min elapsed) ===", flush=True)
        cmd = ["-m", "src.train", "--model", "transformer", "--subset", "include", "--trim-idle",
               "--train-config", "transfer", "--no-sign", "--run-name", run, *extra]
        if (ROOT / "checkpoints" / run / "last.pt").exists():
            cmd.append("--resume")
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-m", "src.evaluate", "--run", run, "--split", "test"], cwd=ROOT, check=True)
    print(f"\nall done in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
