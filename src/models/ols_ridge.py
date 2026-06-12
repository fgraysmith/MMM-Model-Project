import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import CHANNELS


class OLSRidgeModel:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = Ridge(alpha=self.alpha)
        self.coefs_ = None
        self.intercept_ = None

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame({f"spend_{channel}": df[f"spend_{channel}"] for channel in CHANNELS})
        week = df["week"].astype(float)
        features["week"] = week
        features["sin1"] = np.sin(2 * np.pi * week / 52.0)
        features["cos1"] = np.cos(2 * np.pi * week / 52.0)
        features["sin2"] = np.sin(4 * np.pi * week / 52.0)
        features["cos2"] = np.cos(4 * np.pi * week / 52.0)
        return features

    def fit(self, train_df: pd.DataFrame, holdout_df: pd.DataFrame, full_df: pd.DataFrame, channels):
        X = self.build_features(train_df)
        y = train_df["revenue"].values
        self.model.fit(X, y)
        self.coefs_ = dict(zip(X.columns, self.model.coef_))
        self.intercept_ = float(self.model.intercept_)

        contributions = []
        prediction_features = self.build_features(full_df)
        full_predictions = self.model.predict(prediction_features)
        for channel in channels:
            estimated_contribution = (
                self.coefs_.get(f"spend_{channel}", 0.0) * full_df[f"spend_{channel}"]
            )
            contributions.append(
                pd.DataFrame(
                    {
                        "week": full_df["week"],
                        "channel": channel,
                        "estimated_contribution": estimated_contribution,
                    }
                )
            )
        contributions_df = pd.concat(contributions, ignore_index=True)
        holdout_predictions = self.model.predict(self.build_features(holdout_df))
        return {
            "predictions": full_predictions,
            "holdout_predictions": holdout_predictions,
            "contributions": contributions_df,
            "estimated_adstock": {channel: None for channel in channels},
            "estimated_saturation_gamma": {channel: None for channel in channels},
            "posterior_samples": {},
            "ci_coverage_rate": None,
        }
