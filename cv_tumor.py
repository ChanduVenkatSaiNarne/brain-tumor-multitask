"""5-fold cross-validation and the patient-vs-slice leakage experiment (paper 1).

  python cv_tumor.py --figshare-dir DATA --out CV --split patient            # correct protocol
  python cv_tumor.py --figshare-dir DATA --out CV --split slice              # common flawed protocol
  python cv_tumor.py --figshare-dir DATA --out CV --split both --epochs 40   # both, 10 models
  python cv_tumor.py --out CV --summary-only                                 # just rebuild the summary

* --split patient: every patient's slices stay in one fold (leakage-free).
* --split slice:   slices are shuffled individually, so the same patient can be in training and test.
  The gap between the two is the inflation that slice-level evaluation causes.
* Each fold is saved in CV/<split>/fold_<k>/. Finished folds are skipped, so after a Colab
  disconnect just run the same command again.
* CV/cv_summary.json and CV/cv_summary.csv: mean +/- SD over folds for every metric, plus the gap.
"""

import csv
import glob
import json
import os

import numpy as np

from data_utils import cv_splits
from train_tumor import build_parser, set_seed, setup, train_and_evaluate

METRICS = ["test_dice_mean", "test_accuracy", "test_macro_f1"]


def summarise(out):
    rows, summary = [], {}
    for split in ("patient", "slice"):
        results = []
        for p in sorted(glob.glob(os.path.join(out, split, "fold_*", "test_results_tumor.json"))):
            r = json.load(open(p))
            results.append(r)
            rows.append({"split": split, "fold": os.path.basename(os.path.dirname(p)),
                         **{k: r[k] for k in METRICS},
                         **{f"dice_{c}": v for c, v in r["test_dice_per_class"].items()},
                         "test_patients_also_in_training": r.get("test_patients_also_in_training", 0)})
        if not results:
            continue
        s = {"n_folds": len(results)}
        keys = METRICS + [f"dice_{c}" for c in results[0]["test_dice_per_class"]]
        for k in keys:
            vals = np.array([r[k] if k in r else r["test_dice_per_class"][k[5:]] for r in results], float)
            s[k] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
        summary[split] = s
    if "patient" in summary and "slice" in summary:
        summary["inflation_slice_minus_patient"] = {
            k: summary["slice"][k]["mean"] - summary["patient"][k]["mean"]
            for k in summary["patient"] if k != "n_folds"}
    json.dump(summary, open(os.path.join(out, "cv_summary.json"), "w"), indent=2)
    if rows:
        with open(os.path.join(out, "cv_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print("\n=== Cross-validation summary (mean +/- SD over folds) ===")
    names = {"test_dice_mean": "Dice (all)", "test_accuracy": "Type accuracy", "test_macro_f1": "Macro-F1"}
    for split in ("patient", "slice"):
        if split in summary:
            s = summary[split]
            parts = [f"{names.get(k, k.replace('dice_', 'Dice '))} {v['mean']:.3f} +/- {v['sd']:.3f}"
                     for k, v in s.items() if k != "n_folds"]
            print(f"{split:>7} split ({s['n_folds']} folds): " + " | ".join(parts))
    if "inflation_slice_minus_patient" in summary:
        g = summary["inflation_slice_minus_patient"]
        print("Inflation from slice-level splitting: "
              + " | ".join(f"{names.get(k, k.replace('dice_', 'Dice '))} {v:+.3f}" for k, v in g.items()))
    return summary


def main():
    ap = build_parser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--split", default="patient", choices=["patient", "slice", "both"])
    ap.add_argument("--only-fold", type=int, help="Run just this fold (1..folds), e.g. to spread work over sessions")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.summary_only:
        summarise(args.out)
        return

    set_seed(42)
    device, x, m, y, pids, classes = setup(args, ap)
    for split in (["patient", "slice"] if args.split == "both" else [args.split]):
        for fold, tr, va, te in cv_splits(pids, y, k=args.folds, mode=split):
            if args.only_fold and fold != args.only_fold:
                continue
            fold_dir = os.path.join(args.out, split, f"fold_{fold}")
            if os.path.exists(os.path.join(fold_dir, "test_results_tumor.json")):
                print(f"[{split} fold {fold}] already done, skipping")
                continue
            print(f"\n===== {split}-level split, fold {fold}/{args.folds} =====")
            train_and_evaluate(x, m, y, pids, classes, tr, va, te, args, device, fold_dir,
                               check_leakage=(split == "patient"))
            summarise(args.out)
    summarise(args.out)


if __name__ == "__main__":
    main()
