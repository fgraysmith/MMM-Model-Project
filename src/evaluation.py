import numpy as np
import pandas as pd

from src.config import CHANNELS, CHANNEL_SPECS


def compute_contribution_metrics(scenario_df: pd.DataFrame, estimate_df: pd.DataFrame, channels) -> pd.DataFrame:
    true_totals = {
        channel: scenario_df[f"contribution_{channel}"].sum() for channel in channels
    }
    true_total = sum(true_totals.values())
    rows = []
    estimated_total_all = estimate_df["estimated_contribution"].sum()
    for channel in channels:
        estimated_total = estimate_df.loc[estimate_df["channel"] == channel, "estimated_contribution"].sum()
        true_share = true_totals[channel] / true_total if true_total else 0.0
        estimated_share = estimated_total / estimated_total_all if estimated_total_all else 0.0
        rows.append(
            {
                "channel": channel,
                "true_contribution_share": true_share,
                "estimated_contribution_share": estimated_share,
                "contribution_error": abs(estimated_share - true_share),
            }
        )
    return pd.DataFrame(rows)


def compute_holdout_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = actual != 0
    mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) if np.any(mask) else np.nan
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    return {"mape_holdout": float(mape), "rmse_holdout": float(rmse)}


def compute_coverage_rate(true_values: dict, posterior_samples: dict) -> float:
    if not posterior_samples:
        return np.nan
    keys = true_values.keys()
    coverage = []
    for key in keys:
        samples = np.asarray(posterior_samples.get(key, []), dtype=float)
        if samples.size == 0:
            continue
        lower, upper = np.percentile(samples, [2.5, 97.5])
        coverage.append((true_values[key] >= lower) and (true_values[key] <= upper))
    return float(np.mean(coverage)) if coverage else np.nan


def format_results_rows(
    scenario_key: str,
    model_key: str,
    scenario_config,
    contribution_metrics: pd.DataFrame,
    holdout_metrics: dict,
    fit_result: dict,
    runtime: float,
) -> list:
    rows = []
    ci_coverage_rate = fit_result.get("ci_coverage_rate")
    true_adstocks = {
        channel: scenario_config.adstock_overrides.get(channel, CHANNEL_SPECS[channel].true_adstock)
        for channel in CHANNELS
    }
    true_gammas = {
        channel: scenario_config.saturation_overrides.get(channel, CHANNEL_SPECS[channel].saturation_gamma)
        for channel in CHANNELS
    }
    for _, row in contribution_metrics.iterrows():
        channel = row["channel"]
        estimated_adstock = fit_result.get("estimated_adstock", {}).get(channel)
        estimated_gamma = fit_result.get("estimated_saturation_gamma", {}).get(channel)
        rows.append(
            {
                "scenario": scenario_key,
                "model": model_key,
                "channel": channel,
                "true_contribution_share": row["true_contribution_share"],
                "estimated_contribution_share": row["estimated_contribution_share"],
                "contribution_error": row["contribution_error"],
                "true_adstock": true_adstocks[channel],
                "estimated_adstock": estimated_adstock,
                "adstock_recovery_error": None if estimated_adstock is None else abs(
                    estimated_adstock - true_adstocks[channel]
                ),
                "true_saturation_gamma": true_gammas[channel],
                "estimated_saturation_gamma": estimated_gamma,
                "saturation_recovery_error": None if estimated_gamma is None else abs(
                    estimated_gamma - true_gammas[channel]
                ),
                "mape_holdout": holdout_metrics["mape_holdout"],
                "rmse_holdout": holdout_metrics["rmse_holdout"],
                "ci_coverage_rate": ci_coverage_rate,
                "runtime_seconds": runtime,
            }
        )
    return rows
