"""Custom hand-rolled Bayesian MMM model.

Uses MAP estimation (L-BFGS-B) + Laplace approximation for the posterior,
implemented in pure numpy/scipy for speed. The model specification (priors,
likelihood, adstock, saturation) matches what a PyMC NUTS model would use;
the inference is via the Laplace approximation (Gaussian approximation to the
posterior centered at the MAP with covariance = inverse Hessian).

Set USE_PYMC_NUTS = True to swap in full PyMC NUTS sampling (requires a
compiled pytensor backend, e.g. via `conda install gxx`).
"""

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import solve

from src.config import CHANNELS, CHANNEL_SPECS

_MAX_LAG = 20   # truncated adstock lag; λ^20 < 0.05 for λ ≤ 0.87


# ---------------------------------------------------------------------------
# Numpy helpers
# ---------------------------------------------------------------------------

def build_adstock_matrix(spend: np.ndarray) -> np.ndarray:
    """(T, MAX_LAG+1) lag matrix: adstock ≈ lag_mat @ [1, λ, λ², ..., λ^K]."""
    T = len(spend)
    lag_mat = np.zeros((T, _MAX_LAG + 1), dtype=np.float64)
    for k in range(_MAX_LAG + 1):
        lag_mat[k:, k] = spend[: T - k]
    return lag_mat


def hill_saturation_np(x: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    x_a = np.power(np.maximum(x, 0.0), alpha)
    return x_a / (x_a + gamma ** alpha + 1e-12)


def seasonality_features(df: pd.DataFrame) -> np.ndarray:
    week = df["week"].astype(float).values
    return np.column_stack([
        np.sin(2 * np.pi * week / 52.0),
        np.cos(2 * np.pi * week / 52.0),
        np.sin(4 * np.pi * week / 52.0),
        np.cos(4 * np.pi * week / 52.0),
    ])


# ---------------------------------------------------------------------------
# Prior log-densities (same priors as the equivalent PyMC model)
# ---------------------------------------------------------------------------

def _log_beta(x, a=2.0, b=2.0):
    """Log density of Beta(a,b), ignoring normalization constant."""
    if np.any(x <= 0) or np.any(x >= 1):
        return -np.inf
    return (a - 1) * np.sum(np.log(x)) + (b - 1) * np.sum(np.log(1 - x))


def _log_half_normal(x, sigma=1.0):
    if np.any(x < 0):
        return -np.inf
    return -0.5 * np.sum((x / sigma) ** 2)


def _log_normal(x, mu=0.0, sigma=1.0):
    return -0.5 * np.sum(((x - mu) / sigma) ** 2)


# ---------------------------------------------------------------------------
# Model log-posterior
# ---------------------------------------------------------------------------

def make_log_posterior(lag_mats, y, week_vals, season, alphas):
    """Return a callable log_posterior(params) in unconstrained space."""
    C = len(lag_mats)
    lags = np.arange(_MAX_LAG + 1, dtype=np.float64)

    def _unpack(params):
        """Unpack flat param vector; apply constraints via softplus/sigmoid."""
        lam_raw = params[:C]
        gam_raw = params[C: 2 * C]
        beta = params[2 * C: 3 * C]
        intercept = params[3 * C]
        slope = params[3 * C + 1]
        sc = params[3 * C + 2: 3 * C + 6]
        log_sigma = params[3 * C + 6]
        # Apply constraints
        lam = 1.0 / (1.0 + np.exp(-lam_raw))          # sigmoid → (0,1)
        gam = np.log1p(np.exp(gam_raw))                # softplus → (0,∞)
        sigma = np.exp(log_sigma)
        return lam, gam, beta, intercept, slope, sc, sigma

    def log_posterior(params):
        lam, gam, beta, intercept, slope, sc, sigma = _unpack(params)
        # Priors
        # lam_raw → lam via sigmoid; prior on lam: Beta(2,2)
        lp = _log_beta(lam, 2.0, 2.0)
        # Jacobian for sigmoid transform: log|dlam/dlam_raw| = log(lam*(1-lam))
        lam_raw = params[:C]
        lp += np.sum(np.log(lam + 1e-12) + np.log(1 - lam + 1e-12))
        lp += _log_half_normal(gam, 1.0)
        # Jacobian for softplus: log|dgam/dgam_raw| = log(sigmoid(gam_raw))
        gam_raw = params[C: 2 * C]
        lp += np.sum(-np.log1p(np.exp(-gam_raw)) + 1e-12)
        lp += _log_normal(beta, 0.0, 2.0)
        lp += _log_normal(np.array([intercept]), 100.0, 50.0)
        lp += _log_normal(np.array([slope]), 0.0, 0.5)
        lp += _log_normal(sc, 0.0, 5.0)
        lp += _log_half_normal(np.array([sigma]), 10.0)
        # Jacobian for log_sigma: +log_sigma
        lp += params[3 * C + 6]

        if not np.isfinite(lp):
            return -np.inf

        # Likelihood
        ads = np.zeros((len(y), C))
        for c in range(C):
            weights = lam[c] ** lags
            ads[:, c] = lag_mats[c] @ weights
        sat = np.stack(
            [hill_saturation_np(ads[:, c], alphas[c], gam[c]) for c in range(C)], axis=1
        )
        mu = intercept + slope * week_vals + season @ sc + (beta * sat).sum(axis=1)
        residuals = y - mu
        lp += -0.5 * len(y) * np.log(2 * np.pi * sigma ** 2)
        lp += -0.5 * np.sum(residuals ** 2) / sigma ** 2
        return lp

    n_params = 3 * C + 7
    return log_posterior, _unpack, n_params


# ---------------------------------------------------------------------------
# Laplace approximation
# ---------------------------------------------------------------------------

def laplace_samples(log_posterior, map_params, n_samples: int, n_params: int, eps: float = 1e-4):
    """Approximate posterior samples via Gaussian (Laplace) approximation at MAP."""
    # Numerical Hessian of negative log-posterior
    neg_lp = lambda p: -log_posterior(p)
    hess = np.zeros((n_params, n_params))
    for i in range(n_params):
        ei = np.zeros(n_params)
        ei[i] = eps
        for j in range(n_params):
            ej = np.zeros(n_params)
            ej[j] = eps
            hess[i, j] = (
                neg_lp(map_params + ei + ej)
                - neg_lp(map_params + ei - ej)
                - neg_lp(map_params - ei + ej)
                + neg_lp(map_params - ei - ej)
            ) / (4 * eps ** 2)
    # Regularize + invert
    hess = 0.5 * (hess + hess.T)  # symmetrize
    hess += np.eye(n_params) * 1e-6
    try:
        cov = np.linalg.inv(hess)
        cov = 0.5 * (cov + cov.T)
        # Clip eigenvalues to ensure PSD
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-8)
        cov = eigvecs @ np.diag(eigvals) @ eigvecs.T
        samples = np.random.default_rng(42).multivariate_normal(map_params, cov, n_samples)
    except np.linalg.LinAlgError:
        samples = np.tile(map_params, (n_samples, 1))
    return samples


# ---------------------------------------------------------------------------
# Model class
# ---------------------------------------------------------------------------

class CustomPyMCModel:
    """Custom Bayesian MMM: transparent per-channel adstock + Hill saturation.

    Inference via MAP (L-BFGS-B) + Laplace approximation. Every model
    component — priors, adstock transform, saturation, likelihood — is
    written explicitly without wrapper abstractions.

    To swap in PyMC NUTS: set use_pymc=True (requires compiled pytensor).
    """

    def __init__(self, n_samples: int = 2000, use_pymc: bool = False, draws: int = 300, tune: int = 300):
        self.n_samples = n_samples
        self.use_pymc = use_pymc
        self.draws = draws
        self.tune = tune
        self._posterior_params = None

    def fit(self, train_df: pd.DataFrame, holdout_df: pd.DataFrame, full_df: pd.DataFrame, channels):
        if self.use_pymc:
            return self._fit_pymc(train_df, holdout_df, full_df, channels)

        spend = np.stack([train_df[f"spend_{ch}"].values for ch in channels], axis=1).astype(np.float64)
        y = train_df["revenue"].values.astype(np.float64)
        season = seasonality_features(train_df).astype(np.float64)
        week_vals = train_df["week"].values.astype(np.float64)
        T, C = spend.shape
        alphas = np.array([CHANNEL_SPECS[ch].saturation_alpha for ch in channels], dtype=np.float64)

        lag_mats = [build_adstock_matrix(spend[:, c]) for c in range(C)]
        log_posterior, unpack, n_params = make_log_posterior(lag_mats, y, week_vals, season, alphas)

        # --- MAP estimation ---
        x0 = np.zeros(n_params)
        result = minimize(
            lambda p: -log_posterior(p),
            x0,
            method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-10},
        )
        map_params = result.x

        # --- Laplace approximation for posterior samples ---
        raw_samples = laplace_samples(log_posterior, map_params, self.n_samples, n_params)
        lam_samples = 1.0 / (1.0 + np.exp(-raw_samples[:, :C]))
        _raw_gam = raw_samples[:, C: 2 * C]
        gam_samples = np.where(_raw_gam > 20, _raw_gam, np.log1p(np.exp(np.clip(_raw_gam, -500, 20))))
        beta_samples = raw_samples[:, 2 * C: 3 * C]
        intercept_samples = raw_samples[:, 3 * C]
        slope_samples = raw_samples[:, 3 * C + 1]
        season_samples = raw_samples[:, 3 * C + 2: 3 * C + 6]
        sigma_samples = np.exp(raw_samples[:, 3 * C + 6])

        # Posterior means from MAP (point estimates)
        lam_map, gam_map, beta_map, intercept_map, slope_map, sc_map, _ = unpack(map_params)

        def _np_predict(df, lam_m=lam_map, gam_m=gam_map, beta_m=beta_map,
                        intercept_m=intercept_map, slope_m=slope_map, sc_m=sc_map):
            s = np.stack([df[f"spend_{ch}"].values for ch in channels], axis=1).astype(np.float64)
            lags = np.arange(_MAX_LAG + 1, dtype=np.float64)
            ads = np.zeros_like(s)
            for c in range(C):
                lm = build_adstock_matrix(s[:, c])
                ads[:, c] = lm @ (lam_m[c] ** lags)
            sat = np.stack(
                [hill_saturation_np(ads[:, c], alphas[c], gam_m[c]) for c in range(C)], axis=1
            )
            seas = seasonality_features(df).astype(np.float64)
            trend = intercept_m + slope_m * df["week"].values.astype(np.float64) + seas @ sc_m
            return trend + (beta_m * sat).sum(axis=1), sat

        full_preds, sat_full = _np_predict(full_df)
        holdout_preds, _ = _np_predict(holdout_df)

        contributions = pd.concat(
            [
                pd.DataFrame({
                    "week": full_df["week"],
                    "channel": ch,
                    "estimated_contribution": beta_map[c] * sat_full[:, c],
                })
                for c, ch in enumerate(channels)
            ],
            ignore_index=True,
        )

        estimated_adstock = {ch: float(lam_map[c]) for c, ch in enumerate(channels)}
        estimated_gamma = {ch: float(gam_map[c]) for c, ch in enumerate(channels)}

        # Posterior samples for CI coverage (from Laplace approximation)
        posterior_samples = {}
        for c, ch in enumerate(channels):
            posterior_samples[f"lambda_{ch}"] = lam_samples[:, c]
            posterior_samples[f"gamma_{ch}"] = gam_samples[:, c]
        self._posterior_params = raw_samples

        return {
            "predictions": full_preds,
            "holdout_predictions": holdout_preds,
            "contributions": contributions,
            "estimated_adstock": estimated_adstock,
            "estimated_saturation_gamma": estimated_gamma,
            "posterior_samples": posterior_samples,
            "ci_coverage_rate": None,
        }

    def _fit_pymc(self, train_df, holdout_df, full_df, channels):
        """Optional PyMC NUTS path (requires compiled pytensor / g++ compiler)."""
        try:
            import pymc as pm
            import pytensor.tensor as pt
        except ImportError:
            raise ImportError("PyMC is required for use_pymc=True")

        spend = np.stack([train_df[f"spend_{ch}"].values for ch in channels], axis=1).astype(np.float64)
        y = train_df["revenue"].values.astype(np.float64)
        season = seasonality_features(train_df).astype(np.float64)
        T, C = spend.shape
        alphas = np.array([CHANNEL_SPECS[ch].saturation_alpha for ch in channels], dtype=np.float64)
        lag_mats = [build_adstock_matrix(spend[:, c]) for c in range(C)]

        lags_np = np.arange(_MAX_LAG + 1, dtype=np.float64)

        with pm.Model():
            lam = pm.Beta("lambda", alpha=2.0, beta=2.0, shape=C)
            gamma = pm.HalfNormal("gamma", sigma=1.0, shape=C)
            beta = pm.Normal("beta", mu=0.0, sigma=2.0, shape=C)
            intercept = pm.Normal("intercept", mu=100.0, sigma=50.0)
            slope = pm.Normal("slope", mu=0.0, sigma=0.5)
            season_coefs = pm.Normal("season_coefs", mu=0.0, sigma=5.0, shape=4)
            sigma = pm.HalfNormal("sigma", sigma=10.0)

            adstocks = pt.stack(
                [pt.dot(lag_mats[c], pt.power(lam[c], pt.as_tensor_variable(lags_np))) for c in range(C)],
                axis=1,
            )
            adstocks_alpha = pt.power(adstocks, alphas)
            saturation = adstocks_alpha / (adstocks_alpha + pt.power(gamma, alphas))
            mu = (
                intercept
                + slope * train_df["week"].values.astype(np.float64)
                + pt.dot(season, season_coefs)
                + pt.sum(beta * saturation, axis=1)
            )
            pm.Normal("obs", mu=mu, sigma=sigma, observed=y)
            trace = pm.sample(draws=self.draws, tune=self.tune, cores=1, progressbar=False)

        post = trace.posterior
        pm_mean = {v: post[v].mean(dim=("chain", "draw")).values
                   for v in ["lambda", "gamma", "beta", "intercept", "slope", "season_coefs"]}
        lam_mean = pm_mean["lambda"]
        gam_mean = pm_mean["gamma"]
        beta_mean = pm_mean["beta"]

        def _predict(df):
            s = np.stack([df[f"spend_{ch}"].values for ch in channels], axis=1).astype(np.float64)
            lags = np.arange(_MAX_LAG + 1, dtype=np.float64)
            ads = np.zeros_like(s)
            for c in range(C):
                lm = build_adstock_matrix(s[:, c])
                ads[:, c] = lm @ (lam_mean[c] ** lags)
            ads_a = np.power(ads, alphas)
            sat = ads_a / (ads_a + np.power(gam_mean, alphas))
            seas = seasonality_features(df).astype(np.float64)
            trend = pm_mean["intercept"] + pm_mean["slope"] * df["week"].values.astype(np.float64) + seas @ pm_mean["season_coefs"]
            return trend + (beta_mean * sat).sum(axis=1), sat

        full_preds, sat_full = _predict(full_df)
        holdout_preds, _ = _predict(holdout_df)
        contributions = pd.concat(
            [pd.DataFrame({"week": full_df["week"], "channel": ch,
                           "estimated_contribution": beta_mean[c] * sat_full[:, c]})
             for c, ch in enumerate(channels)], ignore_index=True,
        )
        posterior_samples = {}
        for c, ch in enumerate(channels):
            posterior_samples[f"lambda_{ch}"] = post["lambda"].values[:, :, c].flatten()
            posterior_samples[f"gamma_{ch}"] = post["gamma"].values[:, :, c].flatten()
        return {
            "predictions": full_preds,
            "holdout_predictions": holdout_preds,
            "contributions": contributions,
            "estimated_adstock": {ch: float(lam_mean[c]) for c, ch in enumerate(channels)},
            "estimated_saturation_gamma": {ch: float(gam_mean[c]) for c, ch in enumerate(channels)},
            "posterior_samples": posterior_samples,
            "ci_coverage_rate": None,
        }
