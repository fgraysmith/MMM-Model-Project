from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    archetype: str
    true_adstock: float
    saturation_alpha: float
    saturation_gamma: float
    beta: float


@dataclass(frozen=True)
class ScenarioConfig:
    key: str
    name: str
    series_length: int
    correlation_mode: str
    noise_ratio: float
    adstock_overrides: Dict[str, float]
    saturation_overrides: Dict[str, float]
    description: str


CHANNELS = [
    "paid_search",
    "video",
    "paid_social",
    "display",
    "affiliate",
]

CHANNEL_SPECS: Dict[str, ChannelSpec] = {
    "paid_search": ChannelSpec(
        name="Paid Search",
        archetype="Short decay, low saturation",
        true_adstock=0.2,
        saturation_alpha=2.0,
        saturation_gamma=0.5,
        beta=1.8,
    ),
    "video": ChannelSpec(
        name="Video",
        archetype="Long decay, high saturation",
        true_adstock=0.7,
        saturation_alpha=1.5,
        saturation_gamma=0.7,
        beta=1.4,
    ),
    "paid_social": ChannelSpec(
        name="Paid Social",
        archetype="Medium decay",
        true_adstock=0.4,
        saturation_alpha=2.0,
        saturation_gamma=0.6,
        beta=1.2,
    ),
    "display": ChannelSpec(
        name="Display",
        archetype="Short decay",
        true_adstock=0.3,
        saturation_alpha=1.8,
        saturation_gamma=0.4,
        beta=0.9,
    ),
    "affiliate": ChannelSpec(
        name="Affiliate",
        archetype="No adstock, near-linear",
        true_adstock=0.05,
        saturation_alpha=3.0,
        saturation_gamma=0.3,
        beta=0.6,
    ),
}

SCENARIO_CONFIGS: Dict[str, ScenarioConfig] = {
    "ideal": ScenarioConfig(
        key="ideal",
        name="Ideal Conditions",
        series_length=200,
        correlation_mode="low",
        noise_ratio=0.15,
        adstock_overrides={},
        saturation_overrides={},
        description="Low correlation, high signal-to-noise.",
    ),
    "multicollinearity": ScenarioConfig(
        key="multicollinearity",
        name="High Multicollinearity",
        series_length=200,
        correlation_mode="high",
        noise_ratio=0.25,
        adstock_overrides={},
        saturation_overrides={},
        description="High correlation among Video, Paid Social, Display.",
    ),
    "data_scarcity": ScenarioConfig(
        key="data_scarcity",
        name="Data Scarcity",
        series_length=80,
        correlation_mode="moderate",
        noise_ratio=0.25,
        adstock_overrides={},
        saturation_overrides={},
        description="Shorter series with moderate correlation.",
    ),
    "complex_adstock": ScenarioConfig(
        key="complex_adstock",
        name="Complex Adstock Recovery",
        series_length=200,
        correlation_mode="low",
        noise_ratio=0.15,
        adstock_overrides={
            "paid_search": 0.1,
            "video": 0.85,
        },
        saturation_overrides={},
        description="Low correlation and exaggerated adstock contrast.",
    ),
}
