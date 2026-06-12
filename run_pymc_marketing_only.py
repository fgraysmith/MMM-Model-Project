"""Run only the PyMC-Marketing model and append results to the existing CSV."""
import os
import time
import warnings

import pandas as pd

from src.config import SCENARIO_CONFIGS, CHANNELS, CHANNEL_SPECS
from src.dgp import generate_scenario_data
from src.evaluation import compute_holdout_metrics, compute_contribution_metrics, format_results_rows, compute_coverage_rate
from src.models.pymc_marketing_model import PyMCMarketingModel
from src.utils import ensure_dir

OUTPUT_PATH = os.path.join("results", "mmm_benchmark_results.csv")


def main():
    ensure_dir("results")

    # Load existing results to avoid re-running completed combos
    existing = set()
    if os.path.exists(OUTPUT_PATH):
        df_existing = pd.read_csv(OUTPUT_PATH)
        for _, row in df_existing.iterrows():
            existing.add((row["scenario"], row["model"]))
        results = df_existing.to_dict("records")
        print(f"Loaded {len(df_existing)} existing rows, {len(existing)} scenario/model combos done.")
    else:
        results = []

    for scenario_key, scenario_config in SCENARIO_CONFIGS.items():
        if ("pymc_marketing" in {m for (_, m) in existing} and
                (scenario_key, "pymc_marketing") in existing):
            print(f"Skipping pymc_marketing/{scenario_key} — already in CSV.")
            continue

        print(f"Running pymc_marketing for scenario: {scenario_key}")
        scenario_data = generate_scenario_data(scenario_config)
        train_df = scenario_data.iloc[:-20].reset_index(drop=True)
        holdout_df = scenario_data.iloc[-20:].reset_index(drop=True)

        model = PyMCMarketingModel()
        start = time.time()
        try:
            fit_result = model.fit(train_df, holdout_df, scenario_data, CHANNELS)
        except Exception as exc:
            warnings.warn(f"pymc_marketing failed on {scenario_key}: {exc}")
            continue
        runtime = time.time() - start

        if fit_result.get("posterior_samples"):
            true_params = {}
            for ch in CHANNELS:
                true_lam = scenario_config.adstock_overrides.get(ch, CHANNEL_SPECS[ch].true_adstock)
                true_gam = scenario_config.saturation_overrides.get(ch, CHANNEL_SPECS[ch].saturation_gamma)
                true_params[f"lambda_{ch}"] = true_lam
                true_params[f"gamma_{ch}"] = true_gam
            ci_coverage = compute_coverage_rate(true_params, fit_result["posterior_samples"])
            fit_result = dict(fit_result)
            fit_result["ci_coverage_rate"] = ci_coverage

        predictions = fit_result["holdout_predictions"]
        holdout_metrics = compute_holdout_metrics(holdout_df["revenue"].values, predictions)
        contribution_metrics = compute_contribution_metrics(
            scenario_data, fit_result["contributions"], CHANNELS
        )

        for row in format_results_rows(
            scenario_key,
            "pymc_marketing",
            scenario_config,
            contribution_metrics,
            holdout_metrics,
            fit_result,
            runtime,
        ):
            results.append(row)

        pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
        print(f"  -> saved {len(results)} total rows (including new pymc_marketing/{scenario_key})")


if __name__ == "__main__":
    main()
