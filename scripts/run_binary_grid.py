#!/usr/bin/env python
"""Cats vs dogs (Oxford-IIIT Pet, binary labels): the closing binary-classification experiment.

Same protocol as EuroSAT: the learning rate is tuned on 1% of the training data (seed 0) and
reused for 100%; the main runs use 3 seeds. The learning-rate candidates come from LR_GRID in
run_grid.py, and results go to the same files (lr_grid.csv, best_lrs.json, results.csv), so
make_report.py and combine_results.py include them automatically. Finished runs are skipped.

    python run_binary_grid.py --stage lr   --forget-root data/imagenetv2-matched-frequency-format-val
    python run_binary_grid.py --stage main --forget-root data/imagenetv2-matched-frequency-format-val
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_grid as G  # noqa: E402  (shares the learning-rate grid and the run helper)

DATASET = "pets_binary"
TUNE_FRACTION = 0.01
MAIN_FRACTIONS = [0.01, 1.0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["lr", "main"])
    p.add_argument("--models", nargs="+", default=["vit_base_patch16_224", "resnet50"])
    p.add_argument("--methods", nargs="+", default=["linear", "lora", "full"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--data-root", default="./data")
    p.add_argument("--forget-root", default=None)
    p.add_argument("--forget-max-images", type=int, default=10000)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    os.makedirs(a.results_dir, exist_ok=True)
    lr_csv = os.path.join(a.results_dir, "lr_grid.csv")
    main_csv = os.path.join(a.results_dir, "results.csv")
    best_path = os.path.join(a.results_dir, "best_lrs.json")

    if a.stage == "lr":
        done = G.done_ids(lr_csv)
        for model in a.models:
            for method in a.methods:
                for lr in G.lr_values(method, model):
                    G.run(dict(model=model, dataset=DATASET, fraction=TUNE_FRACTION, method=method, lr=lr, seed=0),
                          a, lr_csv, "lr_grid", done)
        with open(os.devnull, "w") as quiet:  # pick_best_lrs prints every dataset; show only this one below
            out, sys.stdout = sys.stdout, quiet
            try:
                G.pick_best_lrs(lr_csv, best_path)
            finally:
                sys.stdout = out
        best = json.load(open(best_path))
        print()
        for model in a.models:
            for method in a.methods:
                key = f"{model}|{DATASET}|{float(TUNE_FRACTION)}|{method}"
                if key in best:
                    grid = G.lr_values(method, model)
                    edge = " (at the edge of the grid)" if best[key] in (min(grid), max(grid)) else ""
                    print(f"best lr  {key:60s} {best[key]:g}{edge}")
        return

    if not os.path.exists(best_path):
        sys.exit("best_lrs.json not found: run --stage lr first")
    best = json.load(open(best_path))
    done = G.done_ids(main_csv)
    for model in a.models:
        for frac in MAIN_FRACTIONS:
            for method in a.methods:
                key = f"{model}|{DATASET}|{float(TUNE_FRACTION)}|{method}"
                if key not in best:
                    sys.exit(f"no tuned learning rate for {key}: run --stage lr first")
                for seed in a.seeds:
                    G.run(dict(model=model, dataset=DATASET, fraction=frac, method=method, lr=best[key], seed=seed),
                          a, main_csv, "main", done)


if __name__ == "__main__":
    main()
