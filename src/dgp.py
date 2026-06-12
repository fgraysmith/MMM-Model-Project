import numpy as np
import pandas as pd

from src.config import CHANNELS, CHANNEL_SPECS, ScenarioConfig


def geometric_adstock(spend: np.ndarray, lam: float) -> np.ndarray:
    output = np.zeros_like(spend, dtype=float)
    for t, value in enumerate(spend):
        output[t] = value + (lam * output[t - 1] if t else 0.0)
    return output


def hill_saturation(x: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    numerator = np.power(x, alpha)
    denominator = numerator + np.power(gamma, alpha)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)


def build_baseline(length: int, noise_std: float = 0.0, random_state: np.random.Generator = None) -> np.ndarray:
    t = np.arange(length, dtype=float)
    intercept = 100.0
    slope = 0.25
    seasonality = np.zeros(length, dtype=float)
    for k in (1, 2):
        seasonality += 15.0 / k * np.sin(2 * np.pi * k * t / 52.0)
        seasonality += 10.0 / k * np.cos(2 * np.pi * k * t / 52.0)
    trend = intercept + slope * t
    if noise_std > 0:
        if random_state is None:
            random_state = np.random.default_rng()
        trend += random_state.normal(0, noise_std, size=length)
    return trend + seasonality


def build_spend_profiles(length: int, scenario: ScenarioConfig, random_state: np.random.Generator) -> pd.DataFrame:
    data = {"week": np.arange(length, dtype=int)}
    base_means = {
        "paid_search": 1.5,
        "video": 2.5,
        "paid_social": 1.2,
        "display": 1.0,
        "affiliate": 0.8,
    }
    base_sds = {
        "paid_search": 0.35,
        "video": 0.5,
        "paid_social": 0.4,
        "display": 0.3,
        "affiliate": 0.2,
    }

    common_season = 1.0 + 0.2 * np.sin(2 * np.pi * np.arange(length) / 52.0)
    q4_uplift = 1.0 + 0.3 * np.where((np.arange(length) % 52) >= 38, 1.0, 0.0)
    january_trough = 0.9 + 0.1 * np.where((np.arange(length) % 52) < 8, -1.0, 0.0)
    global_season = common_season * q4_uplift * january_trough

    correlated_group = ["video", "paid_social", "display"]
    shared_noise = random_state.normal(0, 0.25, size=length) if scenario.correlation_mode == "high" else np.zeros(length)
    for channel in CHANNELS:
        mean = base_means[channel]
        sd = base_sds[channel]
        noise = random_state.normal(0, sd, size=length)
        seasonal = global_season
        if scenario.correlation_mode == "high" and channel in correlated_group:
            seasonal = global_season * (1.0 + 0.25 * shared_noise)
            noise = random_state.normal(0, sd * 1.1, size=length)
        if scenario.correlation_mode == "moderate" and channel in correlated_group:
            seasonal = global_season * (1.0 + 0.15 * shared_noise)
        values = np.exp(random_state.normal(np.log(mean), 0.2, size=length))
        values = values * seasonal
        values += noise
        values = np.clip(values, 0.01, None)
        data[f"spend_{channel}"] = values
    return pd.DataFrame(data)


def generate_scenario_data(scenario: ScenarioConfig, random_seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    length = scenario.series_length
    spend_df = build_spend_profiles(length, scenario, rng)

    baseline = build_baseline(length, noise_std=scenario.noise_ratio * 5.0, random_state=rng)
    rows = []

    contributions = {channel: np.zeros(length, dtype=float) for channel in CHANNELS}
    adstock_values = {}
    saturation_values = {}

    for channel in CHANNELS:
        spec = CHANNEL_SPECS[channel]
        lam = scenario.adstock_overrides.get(channel, spec.true_adstock)
        gamma = scenario.saturation_overrides.get(channel, spec.saturation_gamma)
        alpha = spec.saturation_alpha
        spend = spend_df[f"spend_{channel}"].values
        adstock = geometric_adstock(spend, lam)
        saturation = hill_saturation(adstock, alpha, gamma)
        contribution = spec.beta * saturation

        adstock_values[channel] = adstock
        saturation_values[channel] = saturation
        contributions[channel] = contribution

    total_contribution = sum(contributions.values())
    noise = rng.normal(0, scenario.noise_ratio * np.std(total_contribution), size=length)
    revenue = baseline + total_contribution + noise

    for t in range(length):
        row = {"week": t, "baseline": baseline[t], "revenue": revenue[t]}
        for channel in CHANNELS:
            row[f"adstock_{channel}"] = adstock_values[channel][t]
            row[f"saturation_{channel}"] = saturation_values[channel][t]
            row[f"contribution_{channel}"] = contributions[channel][t]
            row[f"spend_{channel}"] = spend_df.loc[t, f"spend_{channel}"]
        rows.append(row)

    df = pd.DataFrame(rows)
    return df
