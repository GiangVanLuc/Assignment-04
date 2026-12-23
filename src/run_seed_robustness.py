"""Repeat Assignment 04 CNN/baseline comparisons across fixed seeds.

Each seed gets a separate output folder so the original seed-42 artifacts stay
untouched. The same split seed is used by the CNN and its conventional
baseline for a paired comparison.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as exp  # noqa: E402
import run_baselines as baselines  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_metrics(seed: int, out_root: Path) -> dict:
    seed_root = out_root / f"seed_{seed}"
    (seed_root / "figures").mkdir(parents=True, exist_ok=True)
    (seed_root / "metrics").mkdir(parents=True, exist_ok=True)
    exp.SEED = seed
    baselines.SEED = seed
    exp.FIG = str(seed_root / "figures")
    exp.MET = str(seed_root / "metrics")
    baselines.MET = str(seed_root / "metrics")

    seed_everything(seed)
    comments = exp.experiment_comments()
    diabetes = exp.experiment_diabetes()
    house = exp.experiment_house()

    # These use the same sampled subsets and fixed train/validation/test split
    # as their corresponding CNN run for this seed.
    seed_everything(seed)
    comments_baseline = baselines.run_comments()
    diabetes_baseline = baselines.run_diabetes()
    house_baseline = baselines.run_house()

    return {
        "seed": seed,
        "comments": {"cnn_numpy": comments["numpy"], "cnn_pytorch": comments["pytorch"],
                     "baseline_tfidf_logistic": comments_baseline["test"]},
        "diabetes": {"cnn_numpy": diabetes["numpy"], "cnn_pytorch": diabetes["pytorch"],
                     "baseline_logistic": diabetes_baseline["test"]},
        "house": {"cnn_numpy": house["numpy"], "cnn_pytorch": house["pytorch"],
                  "baseline_hist_gradient_boosting": house_baseline["test"]},
    }


def summarize(runs: list[dict]) -> list[dict]:
    metric_map = {
        "comments": ["accuracy", "precision", "recall", "f1"],
        "diabetes": ["accuracy", "precision", "recall", "f1"],
        "house": ["mae_million_vnd", "rmse_million_vnd", "r2"],
    }
    rows = []
    for task, models in runs[0].items():
        if task == "seed":
            continue
        for model in models:
            for metric in metric_map[task]:
                values = [float(run[task][model][metric]) for run in runs]
                rows.append({
                    "task": task,
                    "model": model,
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "sd_sample": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "n_seeds": len(values),
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "robustness_3seed")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = [collect_metrics(seed, args.output) for seed in args.seeds]
    summary = {
        "protocol": {
            "seeds": args.seeds,
            "paired_splits": True,
            "selection": "All hyperparameters/thresholds are reselected on validation for each seed.",
            "test_use": "One evaluation per seed after validation selection.",
            "uncertainty": "Mean and sample standard deviation across three random seeds/splits.",
        },
        "runs": runs,
        "summary": summarize(runs),
    }
    (args.output / "seed_robustness.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    import csv
    with (args.output / "seed_robustness_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary["summary"][0]))
        writer.writeheader()
        writer.writerows(summary["summary"])
    print(json.dumps({"seeds": args.seeds, "summary": summary["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
