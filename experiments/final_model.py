"""Train the final demo model (roadmap step 3): ASL-pretrained, ALL signers, with the no-sign class.

Usage:  python experiments/final_model.py [--dry-run]

With every signer in training there is no unseen signer left to stop on, so the epoch count is
fixed in advance: the MEDIAN best epoch of the 5 ``democv_f<k>`` CV runs, which use exactly this
recipe (ASL init, all signs, no-sign class, configs/transfer.yaml, seed 42). The LR schedule still
spans the configured 200 epochs, as in those runs, and training stops at that epoch. So the final
model sits at the same point of the same schedule as the CV models did at their best epoch.

The rejection threshold for the demo is the median over the 5 CV folds of each fold's validation
threshold (experiments/open_set.py -> open_set_results.json, ``demo_calibration``). It is written
next to the model in experiments/final_isl_demo/demo_config.json, where the browser export
(src/export_onnx.py) reads it.

Run name: final_isl_demo (checkpoints/final_isl_demo/best.pt). Resumable: rerun the same command.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = "final_isl_demo"
CV_RUNS = [f"democv_f{f}" for f in range(5)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print the epoch count and command only")
    args = parser.parse_args()

    missing = [r for r in CV_RUNS if not (ROOT / "experiments" / r / "train_summary.json").exists()]
    if missing:
        sys.exit(f"CV runs not finished: {missing} (python experiments/openset_runs.py --groups democv)")
    best = [json.loads((ROOT / "experiments" / r / "train_summary.json").read_text(encoding="utf-8"))["best_epoch"]
            for r in CV_RUNS]
    epochs = int(np.median(best))
    print(f"democv best epochs {best} -> fixed {epochs} epochs")
    cmd = [sys.executable, "-m", "src.train", "--model", "transformer", "--subset", "include", "--trim-idle",
           "--train-config", "transfer", "--init-from", "transformer_asl_pretrain", "--no-sign", "--all-data",
           "--fixed-epochs", str(epochs), "--run-name", RUN]
    if (ROOT / "checkpoints" / RUN / "last.pt").exists():
        cmd.append("--resume")
    print(" ".join(cmd[1:]))
    if args.dry_run:
        return
    subprocess.run(cmd, cwd=ROOT, check=True)

    results = ROOT / "experiments" / "open_set_results.json"
    calib = json.loads(results.read_text(encoding="utf-8")).get("demo_calibration") if results.exists() else None
    if calib is None or calib["folds"] != 5:
        print("WARNING: no 5-fold demo calibration yet; run experiments/open_set.py, then this script again "
              "(training is already done and will be skipped)")
        return
    demo = {"run": RUN, "fixed_epochs": epochs, "cv_best_epochs": best,
            "rejection_thresholds": calib["thresholds_median_over_folds"],
            "note": "thresholds = median over the 5 democv folds of each fold's validation threshold "
                    "(95% of known-sign val clips kept); see experiments/open_set_results.json"}
    out = ROOT / "experiments" / RUN / "demo_config.json"
    out.write_text(json.dumps(demo, indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
