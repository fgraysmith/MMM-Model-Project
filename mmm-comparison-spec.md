# MMM Model Comparison — Project Specification

## Overview

A synthetic benchmarking framework comparing five Marketing Mix Modeling approaches across four stress-test scenarios. Models are evaluated against a known data-generating process (DGP), enabling direct measurement of parameter recovery accuracy, contribution decomposition error, predictive accuracy, and — for Bayesian models — uncertainty calibration. Results exported as CSV for downstream analysis and LinkedIn article publication.

**Repo:** `mmm-comparison-project`
**Output:** CSV benchmark results + optional Tableau Public dashboard
**Article:** Single long-form LinkedIn article

---

## Models

| ID | Name | Type | Library |
|---|---|---|---|
| `ols_ridge` | OLS / Ridge Regression | Frequentist baseline | scikit-learn |
| `robyn` | Robyn | Ridge + evolutionary optimization | robyn (R) via rpy2 or Python port |
| `meridian` | Meridian | Full Bayesian | meridian (Google) |
| `pymc_marketing` | PyMC-Marketing | Bayesian framework | pymc-marketing |
| `custom_pymc` | Custom PyMC | Hand-rolled Bayesian | pymc |

> **Note on Robyn:** Robyn's native implementation is in R. Options: (a) use rpy2 to call it from Python, (b) use an unofficial Python port, or (c) re-implement its core logic (Ridge + Nevergrad evolutionary optimizer) in Python for full control. Option (c) is recommended for a portfolio piece — it makes the implementation fully transparent and removes R as a dependency.

---

## Data-Generating Process (DGP)

All scenarios share the same DGP structure with scenario-specific parameter overrides.

### Channels (5)

| Channel | Archetype | True Adstock (λ) | Saturation Shape | Notes |
|---|---|---|---|---|
| Paid Search | Short decay, low saturation | 0.2 | Hill α=2, γ=0.5 | Closes intent, rarely saturates |
| Video / TV | Long decay, high saturation | 0.7 | Hill α=1.5, γ=0.7 | Brand building, saturates quickly |
| Paid Social | Medium decay | 0.4 | Hill α=2, γ=0.6 | |
| Display | Short decay | 0.3 | Hill α=1.8, γ=0.4 | |
| Affiliate | No adstock, near-linear | 0.05 | Hill α=3, γ=0.3 | Performance channel |

### Functional Forms

**Adstock (geometric decay):**
```
adstock_t = spend_t + λ * adstock_{t-1}
```

**Saturation (Hill function):**
```
saturation(x) = x^α / (x^α + γ^α)
```

**Revenue DGP:**
```
revenue_t = baseline_t + Σ_c (β_c * saturation(adstock_c_t)) + ε_t

baseline_t = trend_t + seasonality_t
trend_t    = intercept + slope * t
seasonality_t = Σ_k (A_k * sin(2πkt/52) + B_k * cos(2πkt/52))  [k=1,2]
ε_t        ~ Normal(0, σ)
```

**True channel coefficients (β):**
| Channel | β |
|---|---|
| Paid Search | 1.8 |
| Video | 1.4 |
| Paid Social | 1.2 |
| Display | 0.9 |
| Affiliate | 0.6 |

### Spend Simulation
Spend series generated with:
- Base spend per channel (log-normal draws around realistic weekly budgets)
- Seasonal multiplier (Q4 uplift, January trough)
- Random weekly noise
- Scenario-specific correlation structure (see below)

---

## Experimental Scenarios

### Scenario 1 — Ideal Conditions
*Designed to let PyMC-Marketing shine. OLS/Ridge competitive.*

| Parameter | Value |
|---|---|
| Series length | 200 weeks |
| Inter-channel correlation | Low (ρ < 0.3 between all pairs) |
| Signal-to-noise ratio | High (noise = 15% of signal std) |
| Adstock | Default per-channel values above |
| Saturation | Default values above |
| Expected narrative | Framework tools (PyMC-Marketing) recover parameters cleanly. Ridge/OLS surprisingly competitive given clean data. Bayesian methods provide honest uncertainty estimates. |

### Scenario 2 — High Multicollinearity
*Designed to let Robyn shine. OLS/Ridge collapses.*

| Parameter | Value |
|---|---|
| Series length | 200 weeks |
| Inter-channel correlation | High (ρ > 0.7 between Video, Paid Social, Display — all spike Q4 together) |
| Correlation structure | Shared seasonal multiplier across correlated channels |
| Signal-to-noise ratio | Moderate (noise = 25% of signal std) |
| Expected narrative | OLS produces implausible coefficients (negative betas, inflated estimates). Robyn's Ridge regularization shrinks toward plausible values. Bayesian models rely on priors to resolve ambiguity — surfaces the "prior dependence" tradeoff. |

### Scenario 3 — Data Scarcity
*Designed to let Meridian shine. OLS/Ridge unreliable.*

| Parameter | Value |
|---|---|
| Series length | 80 weeks (~1.5 years) |
| Inter-channel correlation | Moderate (ρ ~0.4–0.5) |
| Signal-to-noise ratio | Moderate |
| Adstock | Default |
| Expected narrative | With limited data, frequentist models underfit or overfit. Meridian's research-backed priors (developed against real Google advertiser data) provide strong regularization. Custom PyMC competitive when priors are hand-tuned to match DGP. PyMC-Marketing framework less flexible for prior customization than custom model. |

### Scenario 4 — Complex Adstock Recovery
*Designed to let Custom PyMC shine.*

| Parameter | Value |
|---|---|
| Series length | 200 weeks |
| Inter-channel correlation | Low |
| Adstock | Exaggerated contrast: Paid Search λ=0.1, Video λ=0.85, others moderate |
| Saturation | Default |
| Signal-to-noise ratio | High |
| Key challenge | Correctly identifying the *different* decay rates across channels simultaneously |
| Expected narrative | Adstock and saturation are often not separately identifiable without structural constraints. Custom PyMC with explicit per-channel adstock priors recovers true λ values accurately. PyMC-Marketing's abstraction layer limits prior granularity. Robyn's evolutionary optimizer explores parameter space broadly but without probabilistic guarantees. OLS cannot model adstock at all without manual transformation. |

---

## Evaluation Metrics

Computed for every model × scenario combination.

### 1. Contribution Accuracy
For each channel, compare estimated vs. true revenue contribution share.

```
contribution_error_c = |estimated_share_c - true_share_c|
mean_absolute_contribution_error = mean(contribution_error_c) across channels
```

### 2. Parameter Recovery
For Bayesian models and Robyn (which returns adstock estimates):

```
adstock_recovery_error_c     = |estimated_λ_c - true_λ_c|
saturation_recovery_error_c  = |estimated_γ_c - true_γ_c|
```

OLS/Ridge cannot recover these parameters — recorded as `null`. This is itself a finding.

### 3. Predictive Accuracy
Hold out final 20 weeks of each scenario. Fit on weeks 1 to (T-20), predict weeks (T-19) to T.

```
MAPE = mean(|actual_t - predicted_t| / actual_t)  over holdout window
RMSE = sqrt(mean((actual_t - predicted_t)^2))
```

### 4. Uncertainty Calibration (Bayesian models only)
For each parameter with a known true value, check whether it falls within the model's 95% credible interval.

```
coverage_rate = proportion of parameters where true_value ∈ [CI_lower_95, CI_upper_95]
```

A well-calibrated model should have coverage_rate ≈ 0.95. Overconfident models < 0.95. Overly diffuse models > 0.95.

### 5. Runtime
Wall-clock time to fit each model per scenario. Especially relevant for Meridian and custom PyMC (MCMC sampling).

---

## Output Format

Single CSV: `mmm_benchmark_results.csv`

| Column | Description |
|---|---|
| `scenario` | `ideal`, `multicollinearity`, `data_scarcity`, `complex_adstock` |
| `model` | `ols_ridge`, `robyn`, `meridian`, `pymc_marketing`, `custom_pymc` |
| `channel` | Channel name |
| `true_contribution_share` | Ground truth % of revenue from this channel |
| `estimated_contribution_share` | Model's estimated % |
| `contribution_error` | Absolute difference |
| `true_adstock` | True λ (null for OLS/Ridge) |
| `estimated_adstock` | Model's estimated λ (null if not recovered) |
| `adstock_recovery_error` | Absolute error on λ |
| `true_saturation_gamma` | True γ |
| `estimated_saturation_gamma` | Model's estimate |
| `saturation_recovery_error` | Absolute error on γ |
| `mape_holdout` | MAPE on 20-week holdout |
| `rmse_holdout` | RMSE on 20-week holdout |
| `ci_coverage_rate` | 95% CI coverage (Bayesian only; null otherwise) |
| `runtime_seconds` | Wall-clock fit time |

---

## File / Folder Structure

```
mmm-comparison-project/
├── README.md
├── main.py                    # Orchestrates full benchmark run
├── requirements.txt
│
├── src/
│   ├── config.py              # Scenario definitions, true parameter values
│   ├── dgp.py                 # Data-generating process: spend sim, adstock, saturation, revenue
│   ├── models/
│   │   ├── ols_ridge.py       # scikit-learn Ridge implementation
│   │   ├── robyn_custom.py    # Reimplemented Robyn core: Ridge + Nevergrad optimizer
│   │   ├── meridian_model.py  # Meridian wrapper
│   │   ├── pymc_marketing_model.py  # PyMC-Marketing MMM wrapper
│   │   └── custom_pymc.py     # Hand-rolled PyMC model, no abstraction layer
│   ├── evaluation.py          # All metric computations
│   └── utils.py               # Shared helpers
│
├── data/
│   └── synthetic/             # Generated scenario datasets (gitignored or committed)
│
└── results/
    └── mmm_benchmark_results.csv
```

---

## Key Implementation Notes

### DGP (`dgp.py`)
- Generate spend series first, then apply adstock transformation, then saturation, then multiply by true β, then add baseline and noise
- Store all intermediate values (pre-adstock spend, post-adstock, post-saturation, true contributions) so ground truth metrics can be computed at any granularity
- Expose a `ScenarioConfig` dataclass that `config.py` populates for each scenario

### Custom PyMC Model (`custom_pymc.py`)
The hand-rolled model is the most important implementation in the project. Key design decisions:
- Per-channel adstock parameter with informative Beta prior: `λ_c ~ Beta(α_prior, β_prior)` where priors encode domain knowledge (e.g., paid search expected short decay)
- Per-channel saturation parameters with Half-Normal priors
- Explicit geometric adstock transformation written as a `pytensor` scan operation
- Full posterior sampling via NUTS (No-U-Turn Sampler)
- Key differentiator vs PyMC-Marketing: no wrapper classes, every line of the model is visible and modifiable

### Robyn Reimplementation (`robyn_custom.py`)
Core logic:
1. Apply geometric adstock transformation using configurable λ grid
2. Apply Hill saturation transformation using configurable α, γ grid
3. Fit Ridge regression on transformed features
4. Use Nevergrad evolutionary optimizer to search over adstock/saturation parameter space, minimizing Ridge CV loss
5. Return best-fit parameters and decomposition

This is the part that makes Robyn "black box" — the optimizer explores the space but doesn't give you uncertainty estimates or principled parameter posteriors.

### Evaluation (`evaluation.py`)
- Compute true contributions from DGP intermediate values: `true_contribution_c_t = β_c * saturation(adstock_c_t)`
- Aggregate to total contribution share per channel
- All models should return a `contributions_df` with columns `[week, channel, estimated_contribution]`
- Coverage rate computation requires posterior samples — models should optionally return `posterior_samples` dict

---

## Build Order

Recommended sequence for vibe-coding:

1. `config.py` — define scenario configs and true parameters as dataclasses
2. `dgp.py` — build and validate data-generating process; plot generated series before proceeding
3. `evaluation.py` — build metric functions against known values from DGP
4. `models/ols_ridge.py` — simplest model, validates the pipeline end-to-end
5. `models/custom_pymc.py` — most important model; get this right before the frameworks
6. `models/pymc_marketing_model.py`
7. `models/meridian_model.py`
8. `models/robyn_custom.py` — most complex to reimplement; leave until pipeline is proven
9. `main.py` — orchestrate all scenarios × models, write CSV
10. Tableau / visualizations (optional, post-build)