# MMM Model Comparison Project

A synthetic benchmarking framework comparing five Marketing Mix Modeling approaches across four stress-test scenarios. Ground-truth parameters are known, enabling direct measurement of parameter recovery, contribution attribution accuracy, holdout forecast error, and posterior calibration.

## Models

| Model | Description |
|-------|-------------|
| `ols_ridge` | OLS with Ridge regularisation; no uncertainty quantification |
| `robyn` | Ridge regression with random-search adstock/saturation optimisation (Robyn-style) |
| `custom_pymc` | Scipy MAP + Laplace approximation; fast Bayesian inference without MCMC |
| `meridian` | Google Meridian (TensorFlow Probability NUTS); uses `Analyzer` for predictions |
| `pymc_marketing` | PyMC-Marketing geometric adstock + Hill saturation with NUTS |

## Scenarios

| Scenario | Training weeks | Description |
|----------|---------------|-------------|
| `ideal` | 180 | Clean data, standard conditions |
| `multicollinearity` | 180 | Correlated channel spend |
| `data_scarcity` | 60 | Short history |
| `complex_adstock` | 180 | Heterogeneous adstock decay rates |

## Benchmark results

95 of 100 model × scenario combinations completed. `multicollinearity, pymc_marketing` failed due to NaN overflow in pytensor's pure-Python gradient computation (no C++ compiler present); all other combinations produced valid results.

Averages across completed scenarios:

| Model | Holdout MAPE | Contrib error | CI coverage | Avg runtime |
|-------|-------------|---------------|-------------|-------------|
| OLS/Ridge | **0.71%** | 8.5% | — | <1 s |
| Custom PyMC | 2.2% | 9.2% | 75% | 4 s |
| Meridian | 8.0% | **4.1%** | **95%** | 204 s |
| Robyn | 9.6% | 54% | — | <1 s |
| PyMC-Marketing | 10.1% | 7.8% | 83% | 1962 s |

**CI coverage** is the fraction of true parameters (adstock λ and saturation γ per channel) captured by the model's 95% credible intervals. Target is 95%.

Key findings:
- OLS wins on holdout MAPE but provides no uncertainty estimates.
- Robyn attribution accuracy degrades sharply under multicollinearity and data scarcity (54% average contribution error).
- Meridian has the best-calibrated posteriors (95% CI coverage) and lowest contribution error, at the cost of ~3 minutes per fit.
- Custom PyMC (Laplace) offers near-OLS forecast accuracy in ~4 seconds with uncertainty quantification, but CIs are too narrow (75% vs 95% target) — expected for a Laplace approximation.
- PyMC-Marketing achieves reasonable CI coverage (83%) but requires 30+ minutes per scenario without a C++ compiler.

## Structure

```
main.py                        — runs all models across all scenarios, saves CSV
run_pymc_marketing_only.py     — targeted re-run for pymc_marketing, appends to CSV
requirements.txt
src/
  config.py                    — scenario definitions, channel specs, true parameters
  dgp.py                       — synthetic data generation (adstock + Hill saturation)
  evaluation.py                — MAPE, RMSE, contribution metrics, CI coverage rate
  models/
    ols_ridge.py
    robyn_custom.py
    custom_pymc.py
    meridian_model.py
    pymc_marketing_model.py
data/synthetic/                — generated CSVs per scenario
results/
  mmm_benchmark_results.csv    — benchmark output (95 rows)
  benchmark_log.txt            — main run log
  pymc_marketing_log.txt       — pymc_marketing pass log
```

## Install

```bash
python -m pip install -r requirements.txt
```

Meridian and PyMC-Marketing require additional dependencies not listed in `requirements.txt`; see their respective package documentation. A C++ compiler (`g++`) significantly speeds up pytensor-based models.

## Run

```bash
python main.py
```

Missing optional dependencies are warned and skipped; remaining models still run. To fill in only the `pymc_marketing` rows on an existing CSV:

```bash
python run_pymc_marketing_only.py
```
