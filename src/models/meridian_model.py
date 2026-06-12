import numpy as np
import pandas as pd

try:
    import xarray as xr
    import tensorflow as tf
    from meridian.data.input_data import InputData
    from meridian.model.model import Meridian
    from meridian.model import spec
    from meridian.analysis.analyzer import Analyzer
    HAS_MERIDIAN = True
except ImportError:
    HAS_MERIDIAN = False

from src.config import CHANNELS


_REFERENCE_DATE = pd.Timestamp("2020-01-06")


def _week_to_datestr(week_series: pd.Series) -> list:
    dates = _REFERENCE_DATE + pd.to_timedelta(week_series.astype(int), unit="W")
    return dates.dt.strftime("%Y-%m-%d").tolist()


def _build_input_data(df: pd.DataFrame, channels) -> "InputData":
    dates = _week_to_datestr(df["week"])
    geos = ["national"]
    media_channel_names = [f"spend_{ch}" for ch in channels]
    T = len(df)
    C = len(channels)

    spend = np.stack([df[f"spend_{ch}"].values for ch in channels], axis=1).astype(float)

    kpi = xr.DataArray(
        df["revenue"].values.reshape(T, 1).astype(float),
        dims=["time", "geo"],
        coords={"time": dates, "geo": geos},
        name="kpi",
    )
    media = xr.DataArray(
        spend.reshape(1, T, C),
        dims=["geo", "media_time", "media_channel"],
        coords={"geo": geos, "media_time": dates, "media_channel": media_channel_names},
        name="media",
    )
    media_spend = xr.DataArray(
        spend.reshape(1, T, C),
        dims=["geo", "time", "media_channel"],
        coords={"geo": geos, "time": dates, "media_channel": media_channel_names},
        name="media_spend",
    )
    population = xr.DataArray(
        np.array([1.0]),
        dims=["geo"],
        coords={"geo": geos},
        name="population",
    )
    # Empty controls array avoids None → TF Tensor conversion error
    controls = xr.DataArray(
        np.zeros((1, T, 0)),
        dims=["geo", "time", "control_variable"],
        coords={"geo": geos, "time": dates},
        name="controls",
    )
    return InputData(
        kpi=kpi,
        kpi_type="revenue",
        controls=controls,
        population=population,
        revenue_per_kpi=None,
        media=media,
        media_spend=media_spend,
    )


class MeridianModel:
    def __init__(self, n_chains: int = 1, n_adapt: int = 200, n_burnin: int = 200, n_keep: int = 300):
        self.n_chains = n_chains
        self.n_adapt = n_adapt
        self.n_burnin = n_burnin
        self.n_keep = n_keep
        self.mmm = None

    def fit(self, train_df: pd.DataFrame, holdout_df: pd.DataFrame, full_df: pd.DataFrame, channels):
        if not HAS_MERIDIAN:
            raise ImportError("meridian is required for MeridianModel")

        input_data = _build_input_data(train_df, channels)
        mmm = Meridian(input_data=input_data, model_spec=spec.ModelSpec())
        mmm.sample_posterior(
            n_chains=self.n_chains,
            n_adapt=self.n_adapt,
            n_burnin=self.n_burnin,
            n_keep=self.n_keep,
            seed=2026,
        )
        self.mmm = mmm

        C = len(channels)
        T_train = len(train_df)
        T_h = len(holdout_df)

        analyzer = Analyzer(mmm)

        # Training predictions in original revenue scale — shape (1, n_keep, T_train)
        eo = analyzer.expected_outcome(
            use_posterior=True,
            aggregate_geos=True,
            aggregate_times=False,
            inverse_transform_outcome=True,
        ).numpy()  # (1, n_keep, T_train)
        train_preds_mean = eo[0].mean(axis=0)  # (T_train,)

        # Per-channel media contributions in original scale — shape (1, n_keep, T_train, C)
        io = analyzer.incremental_outcome(
            use_posterior=True,
            aggregate_geos=True,
            aggregate_times=False,
            inverse_transform_outcome=True,
        ).numpy()  # (1, n_keep, T_train, C)
        train_contrib_mean = io[0].mean(axis=0)  # (T_train, C)

        # Non-media baseline = predictions minus all media contributions
        baseline_train = train_preds_mean - train_contrib_mean.sum(axis=1)

        # Extrapolate baseline to holdout via linear trend on last 20 weeks
        window = min(20, T_train)
        t_fit = np.arange(T_train - window, T_train, dtype=float)
        t_holdout = np.arange(T_train, T_train + T_h, dtype=float)
        slope_coeff = np.polyfit(t_fit, baseline_train[T_train - window:], 1)
        holdout_baseline = np.polyval(slope_coeff, t_holdout)

        # Holdout media contributions via roi_m × holdout_spend (linear approximation)
        post = mmm.inference_data.posterior
        roi_mean = post["roi_m"].mean(dim=["chain", "draw"]).values.flatten()[:C]
        holdout_spend = np.stack([holdout_df[f"spend_{ch}"].values for ch in channels], axis=1).astype(float)
        holdout_contrib = holdout_spend * roi_mean  # (T_h, C)
        holdout_preds = holdout_baseline + holdout_contrib.sum(axis=1)

        # --- Build contributions DataFrame for full_df ---
        # Use training contributions from Analyzer; holdout from roi_m × spend
        contrib_rows = []
        for c, ch in enumerate(channels):
            for t, week in enumerate(train_df["week"].values):
                contrib_rows.append({
                    "week": int(week),
                    "channel": ch,
                    "estimated_contribution": float(train_contrib_mean[t, c]),
                })
            for t, week in enumerate(holdout_df["week"].values):
                contrib_rows.append({
                    "week": int(week),
                    "channel": ch,
                    "estimated_contribution": float(holdout_contrib[t, c]),
                })
        contributions_df = pd.DataFrame(contrib_rows)

        # --- Parameter estimates ---
        alpha_mean = post["alpha_m"].mean(dim=["chain", "draw"]).values.flatten()[:C]
        ec_mean = (
            post["ec_m"].mean(dim=["chain", "draw"]).values.flatten()[:C]
            if "ec_m" in post else np.ones(C)
        )
        estimated_adstock = {ch: float(alpha_mean[c]) for c, ch in enumerate(channels)}
        estimated_gamma = {ch: float(ec_mean[c]) for c, ch in enumerate(channels)}

        # --- Posterior samples for CI coverage ---
        posterior_samples = {}
        if "alpha_m" in post:
            for c, ch in enumerate(channels):
                if c < post["alpha_m"].values.shape[-1]:
                    posterior_samples[f"lambda_{ch}"] = post["alpha_m"].values[:, :, c].flatten()
        if "ec_m" in post:
            for c, ch in enumerate(channels):
                if c < post["ec_m"].values.shape[-1]:
                    posterior_samples[f"gamma_{ch}"] = post["ec_m"].values[:, :, c].flatten()

        full_preds = np.concatenate([train_preds_mean, holdout_preds])

        return {
            "predictions": full_preds,
            "holdout_predictions": holdout_preds,
            "contributions": contributions_df,
            "estimated_adstock": estimated_adstock,
            "estimated_saturation_gamma": estimated_gamma,
            "posterior_samples": posterior_samples,
            "ci_coverage_rate": None,
        }


__all__ = ["MeridianModel"]
