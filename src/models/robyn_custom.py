import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

try:
    import nevergrad as ng
except ImportError:
    ng = None

from src.config import CHANNELS, CHANNEL_SPECS


def geometric_adstock(spend: np.ndarray, lam: float) -> np.ndarray:
    output = np.zeros_like(spend, dtype=float)
    for t, value in enumerate(spend):
        output[t] = value + (lam * output[t - 1] if t else 0.0)
    return output


def hill_saturation(x: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    numerator = np.power(x, alpha)
    denominator = numerator + np.power(gamma, alpha)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)


class RobynCustomModel:
    def __init__(self, ridge_alpha: float = 1.0, iterations: int = 40):
        self.ridge_alpha = ridge_alpha
        self.iterations = iterations
        self.best_params = None
        self.model = None

    def transform_features(self, df: pd.DataFrame, params: dict) -> pd.DataFrame:
        features = {}
        for channel in CHANNELS:
            lam = params[f"lambda_{channel}"]
            gamma = params[f"gamma_{channel}"]
            alpha = CHANNEL_SPECS[channel].saturation_alpha
            adstock = geometric_adstock(df[f"spend_{channel}"].values, lam)
            saturation = hill_saturation(adstock, alpha, gamma)
            features[f"x_{channel}"] = saturation
        return pd.DataFrame(features)

    def objective(self, params: dict, df: pd.DataFrame, y: np.ndarray) -> float:
        X = self.transform_features(df, params)
        model = Ridge(alpha=self.ridge_alpha)
        model.fit(X, y)
        predictions = model.predict(X)
        return mean_squared_error(y, predictions)

    def search_parameters(self, train_df: pd.DataFrame, y: np.ndarray) -> dict:
        bounds = []
        param_names = []
        x0 = []
        for channel in CHANNELS:
            param_names.extend([f"lambda_{channel}", f"gamma_{channel}"])
            x0.extend([0.3, 0.5])
            bounds.append((0.01, 0.95))
            bounds.append((0.1, 1.5))

        if ng is not None:
            optimizer = ng.optimizers.OnePlusOne(parametrization=len(param_names), budget=self.iterations)
            parametrization = optimizer.parametrization
            for _ in range(self.iterations):
                candidate = optimizer.ask()
                values = np.clip(candidate.value, np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds]))
                param_dict = dict(zip(param_names, values))
                loss = self.objective(param_dict, train_df, y)
                optimizer.tell(candidate, loss)
            recommendation = optimizer.provide_recommendation().value
            best_values = np.clip(recommendation, np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds]))
        else:
            best_loss = np.inf
            best_values = np.array(x0)
            for _ in range(self.iterations):
                proposal = np.array([np.random.uniform(low, high) for low, high in bounds])
                params = dict(zip(param_names, proposal))
                loss = self.objective(params, train_df, y)
                if loss < best_loss:
                    best_loss = loss
                    best_values = proposal
        return dict(zip(param_names, best_values))

    def fit(self, train_df: pd.DataFrame, holdout_df: pd.DataFrame, full_df: pd.DataFrame, channels):
        y = train_df["revenue"].values
        best_params = self.search_parameters(train_df, y)
        X_train = self.transform_features(train_df, best_params)
        X_full = self.transform_features(full_df, best_params)
        ridge = Ridge(alpha=self.ridge_alpha)
        ridge.fit(X_train, y)
        self.model = ridge
        self.best_params = best_params

        contributions = []
        for channel in channels:
            contributions.append(
                pd.DataFrame(
                    {
                        "week": full_df["week"],
                        "channel": channel,
                        "estimated_contribution": (
                            ridge.coef_[X_full.columns.get_loc(f"x_{channel}")] * X_full[f"x_{channel}"]
                        ),
                    }
                )
            )
        contributions_df = pd.concat(contributions, ignore_index=True)
        full_predictions = ridge.predict(X_full)
        holdout_predictions = ridge.predict(self.transform_features(holdout_df, best_params))

        estimated_adstock = {channel: best_params[f"lambda_{channel}"] for channel in channels}
        estimated_saturation_gamma = {channel: best_params[f"gamma_{channel}"] for channel in channels}

        return {
            "predictions": full_predictions,
            "holdout_predictions": holdout_predictions,
            "contributions": contributions_df,
            "estimated_adstock": estimated_adstock,
            "estimated_saturation_gamma": estimated_saturation_gamma,
            "posterior_samples": {},
            "ci_coverage_rate": None,
        }
