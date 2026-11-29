#!/usr/bin/env python
"""Reproduce the whole BrewCast ML pipeline with ONE command.

    python scripts/train.py            # full run (~3-4 minutes)
    python scripts/train.py --quick    # smaller tuning budget (~1 minute)

What it does
------------
1. loads and validates data/raw/S4_iloilo_coffee_shop_daily_sales.csv
2. builds features and a chronological train (2023-24) / test (2025) split
3. cross-validates + tunes 6 models with expanding-window time-series CV
4. selects the final model using VALIDATION error only
5. scores every model once on the held-out 2025 test set
6. computes feature importance, error analysis and ablation studies
7. refits the chosen model on all data and saves
       models/brewcast_model.joblib  + models/model_metadata.json
       reports/tables/*.csv          + reports/figures/*.png

Run it from the repository root. The Streamlit app only READS the saved files.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `brewcast` importable

import matplotlib

matplotlib.use("Agg")  # no display needed (works on servers / CI)

from brewcast import config as C  # noqa: E402
from brewcast.reporting import save_eda_figures, save_evaluation_figures  # noqa: E402
from brewcast.training import run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export the BrewCast model.")
    parser.add_argument("--quick", action="store_true", help="use a smaller hyper-parameter search (faster)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    start = time.time()
    results = run_pipeline(save=True, n_iter=4 if args.quick else C.N_ITER_SEARCH)
    print("Saving figures ...")
    save_eda_figures(results["data"]["df"])
    save_evaluation_figures(results)

    m = results["final_metrics"]
    print("\n" + "=" * 64)
    print(f"FINAL MODEL : {results['candidates'][results['final_key']].label}")
    print(f"TEST (2025) : MAE {m['MAE']:.2f} cups | RMSE {m['RMSE']:.2f} | R2 {m['R2']:.3f} | MAPE {m['MAPE_%']:.1f}%")
    print(f"80% interval coverage on test: {results['interval']['test_coverage']:.1%}")
    print(f"Saved model : {C.MODEL_PATH.relative_to(C.ROOT_DIR)}")
    print(f"Finished in {time.time() - start:.0f} s")
    print("=" * 64)


if __name__ == "__main__":
    main()
