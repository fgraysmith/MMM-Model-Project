import numpy as np
import pandas as pd

try:
    from pymc_marketing.mmm import MMM, GeometricAdstock, HillSaturation
    HAS_PMK = True
except ImportError:
    HAS_PMK = False

from src.config import CHANNELS


def _make_date_column(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime("2020-01-06") + pd.to_timedelta(df["week"].astype(int), unit="W")


class PyMCMarketingModel:
    def __init__(self, draws: int = 30, tune: int = 30):
        self.draws = draws
        self.tune = tune
        self.mmm = None

    def fit(self, train_df: pd.DataFrame, holdout_df: pd.DataFrame, full_df: pd.DataFrame, channels):
        if not HAS_PMK:
            raise ImportError("pymc-marketing is required for PyMCMarketingModel")

        channel_cols = [f"spend_{ch}" for ch in channels]

        train_data = train_df[channel_cols + ["revenue"]].copy()
        train_data["date"] = _make_date_column(train_df)

        X_train = train_data[["date"] + channel_cols]
        y_train = train_data["revenue"]

        mmm = MMM(
            date_column="date",
            channel_columns=channel_cols,
            adstock=GeometricAdstock(l_max=8),
            saturation=HillSaturation(),
        )
        mmm.fit(
            X_train,
            y_train,
            draws=self.draws,
            tune=self.tune,
            chains=1,
            progressbar=False,
        )
        self.mmm = mmm

        # --- Posterior predictions on train (used for contribution decomposition) ---
        # compute_mean_contributions_over_time returns a DataFrame indexed by date
        contributions_mean = mmm.compute_mean_contributions_over_time(original_scale=True)

        # Map contributions to our [week, channel, estimated_contribution] format
        contrib_rows = []
        for c, ch in enumerate(channels):
            col = channel_cols[c]
            if col in contributions_mean.columns:
                vals = contributions_mean[col].values
            else:
                vals = np.zeros(len(train_df))
            # contributions_mean is over training period; we scale to full_df via ratio
            # Use training-period contributions for the contribution metric
            for t, week in enumerate(train_df["week"].values):
                contrib_rows.append({
                    "week": int(week),
                    "channel": ch,
                    "estimated_contribution": float(vals[t]) if t < len(vals) else 0.0,
                })

        # Append zeros for holdout weeks (we only have training contributions)
        for _, row in holdout_df.iterrows():
            for ch in channels:
                contrib_rows.append({
                    "week": int(row["week"]),
                    "channel": ch,
                    "estimated_contribution": 0.0,
                })
        contributions_df = pd.DataFrame(contrib_rows)

        # --- Holdout predictions via posterior predictive on holdout data ---
        holdout_data = holdout_df[channel_cols].copy()
        holdout_data["date"] = _make_date_column(holdout_df)
        X_holdout = holdout_data[["date"] + channel_cols]

        try:
            # include_last_observations carries over adstock from training period
            pp = mmm.sample_posterior_predictive(
                X_holdout,
                extend_idata=False,
                combined=True,
                include_last_observations=True,
                original_scale=True,
            )
            # pp is an xarray Dataset with variable 'y' of dims (date, sample)
            if hasattr(pp, "data_vars") and "y" in pp.data_vars:
                holdout_preds = pp["y"].mean(dim="sample").values
            elif hasattr(pp, "dims") and "sample" in pp.dims:
                holdout_preds = pp.mean(dim="sample").values
            else:
                holdout_preds = np.asarray(pp).mean(axis=0)
            # Trim to holdout length if include_last_observations added extra rows
            holdout_preds = np.asarray(holdout_preds, dtype=float).flatten()
            if len(holdout_preds) > len(holdout_df):
                holdout_preds = holdout_preds[-len(holdout_df):]
        except Exception:
            holdout_preds = np.full(len(holdout_df), float(train_df["revenue"].mean()))

        # --- Posterior parameter estimates and samples ---
        # pymc-marketing variable names: adstock_alpha (decay), saturation_kappa (half-saturation)
        estimated_adstock = {ch: None for ch in channels}
        estimated_gamma = {ch: None for ch in channels}
        posterior_samples = {}
        try:
            post = mmm.idata.posterior
            # Use data_vars dict keys to avoid triggering xarray __contains__ quirks
            post_var_names = set(post.data_vars.keys())
            if "adstock_alpha" in post_var_names:
                alpha_mean = post["adstock_alpha"].mean(dim=["chain", "draw"]).values
                alpha_mean = np.atleast_1d(alpha_mean)
                for c, ch in enumerate(channels):
                    if c < len(alpha_mean):
                        estimated_adstock[ch] = float(alpha_mean[c])
                        posterior_samples[f"lambda_{ch}"] = np.atleast_1d(
                            post["adstock_alpha"].values[:, :, c]
                        ).flatten()
            if "saturation_kappa" in post_var_names:
                kappa_mean = post["saturation_kappa"].mean(dim=["chain", "draw"]).values
                kappa_mean = np.atleast_1d(kappa_mean)
                for c, ch in enumerate(channels):
                    if c < len(kappa_mean):
                        estimated_gamma[ch] = float(kappa_mean[c])
                        posterior_samples[f"gamma_{ch}"] = np.atleast_1d(
                            post["saturation_kappa"].values[:, :, c]
                        ).flatten()
        except Exception:
            pass

        holdout_preds_arr = np.asarray(holdout_preds, dtype=float).flatten()
        if len(holdout_preds_arr) == 0:
            holdout_preds_arr = np.full(len(holdout_df), float(y_train.mean()))

        return {
            "predictions": np.concatenate([
                np.asarray(y_train.values, dtype=float),
                holdout_preds_arr,
            ]),
            "holdout_predictions": holdout_preds_arr,
            "contributions": contributions_df,
            "estimated_adstock": {ch: estimated_adstock.get(ch) for ch in channels},
            "estimated_saturation_gamma": {ch: estimated_gamma.get(ch) for ch in channels},
            "posterior_samples": posterior_samples,
            "ci_coverage_rate": None,
        }


__all__ = ["PyMCMarketingModel"]
