import os
import time
import warnings

import pandas as pd

from src.config import SCENARIO_CONFIGS, CHANNELS, CHANNEL_SPECS
from src.dgp import generate_scenario_data
from src.evaluation import compute_holdout_metrics, compute_contribution_metrics, format_results_rows, compute_coverage_rate
from src.models.ols_ridge import OLSRidgeModel
from src.models.robyn_custom import RobynCustomModel
from src.models.custom_pymc import CustomPyMCModel
from src.utils import ensure_dir

MODEL_CLASSES = {
    "ols_ridge": OLSRidgeModel,
    "robyn": RobynCustomModel,
    "custom_pymc": CustomPyMCModel,
}

OPTIONAL_MODELS = [
    ("pymc_marketing", "src.models.pymc_marketing_model", "PyMC-Marketing"),
    ("meridian", "src.models.meridian_model", "Meridian"),
]


def import_optional_model(module_path):
    try:
        module = __import__(module_path, fromlist=["*"])
        return module
    except Exception:
        return None


def main():
    ensure_dir("results")
    ensure_dir("data/synthetic")

    results = []
    missing_models = []

    optional_modules = {}
    for model_name, module_path, display_name in OPTIONAL_MODELS:
        module = import_optional_model(module_path)
        if module is None:
            missing_models.append(display_name)
        else:
            optional_modules[model_name] = module
            MODEL_CLASSES[model_name] = getattr(module, module.__all__[0])

    if missing_models:
        warnings.warn(
            "Optional models not available: {}. Running available models only.".format(
                ", ".join(missing_models)
            )
        )

    for scenario_key, scenario_config in SCENARIO_CONFIGS.items():
        print(f"Running scenario: {scenario_key}")
        scenario_data = generate_scenario_data(scenario_config)
        scenario_data.to_csv(f"data/synthetic/{scenario_key}.csv", index=False)

        train_df = scenario_data.iloc[:-20].reset_index(drop=True)
        holdout_df = scenario_data.iloc[-20:].reset_index(drop=True)

        for model_key, model_cls in MODEL_CLASSES.items():
            print(f"  Fitting model: {model_key}")
            model = model_cls()
            start = time.time()
            try:
                fit_result = model.fit(train_df, holdout_df, scenario_data, CHANNELS)
            except Exception as exc:
                warnings.warn(f"Model {model_key} failed: {exc}")
                continue
            runtime = time.time() - start

            # Compute CI coverage if the model returned posterior samples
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
                model_key,
                scenario_config,
                contribution_metrics,
                holdout_metrics,
                fit_result,
                runtime,
            ):
                results.append(row)

            # Flush results after each model so progress is not lost on failure
            output_path = os.path.join("results", "mmm_benchmark_results.csv")
            _flush_results(results, output_path)
            print(f"    -> saved {len(results)} rows so far")

    df = pd.DataFrame(results)
    output_path = os.path.join("results", "mmm_benchmark_results.csv")
    df.to_csv(output_path, index=False)
    print(f"Benchmark complete. Results saved to {output_path}")


def _flush_results(results, output_path):
    if results:
        pd.DataFrame(results).to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
