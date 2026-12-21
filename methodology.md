# Research methodology

## Question and estimand

Estimate a country's annual renewable electricity generation (TWh) at year t+h, where t is the forecast decision origin, and h is 1 or 3. The project uses a pooled model trained on many country-year observations; it is a prediction task, not an estimate of a causal effect of capacity expansion.

## Audit and sample construction

The master is keyed by country/economy ISO3 code and calendar year. The code rejects duplicate and missing keys and invalid negative values in nonnegative predictors. The technology layer is independently checked for uniqueness and expected source labels. Exact year joins generate historical growth, not the previous observed row (which might skip a missing year). The supplied supervised files are checked against reconstructed origin, target year, origin generation and log-growth labels. Missing anchor or target levels remove an example. Missing predictor values remain missing before fitting.

### Information sets

Let s = t - d be the latest available input year, with d = 0 for the primary experiment or d = 1 for the publication-delay sensitivity. For each h, the target is generation at t+h, and the anchor is generation at s. Every input variable in a row is sourced from year s or earlier. Decision-origin existence and exact target-year availability are required; the experiment is conditional on observed labels.

All candidate models share the same test examples within each horizon. The two information-set test populations are intersected by country, origin and target year; here no test rows were lost by the intersection.

### Features

The allow-list in [src/forecast.py](../src/forecast.py) includes 25 numeric predictors:

- log1p generation, total renewable capacity, electricity demand, hydro/wind/solar generation and installed capacity; GDP per capita and population;
- signed-log transformations of each technology's annual capacity additions (negative revisions retained);
- renewable share, technology capacity shares, GDP growth, urban population, electricity access, capital formation and industry value-added shares;
- differences in log1p generation over one and three calendar years.

The original master contains derived capacity changes and shares. Their upstream construction has not been independently reproduced. No target-year columns, country IDs or unavailable hydrology/project-pipeline fields are included.

## Models

Define the learning target as:

```text
growth = log(1 + generation[t+h]) - log(1 + generation[s])
prediction = exp(max(0, log(1 + generation[s]) + predicted_growth)) - 1
```

The nonnegative reconstructed level accommodates zero-generation observations, without clipping large forecasts to unseen target values.

| Estimator | Specification |
|---|---|
| Persistence | Predicted growth = 0; use anchor generation |
| Historical trend | Annualize last 3 years' log growth and extrapolate over h+d years; zero growth if three-year history is missing |
| Ridge regression | Median imputation with missingness indicators, standardization and L2 regularization (alpha=10), fitted only on training rows |
| Gradient boosting | Histogram gradient boosting with native missingness handling; 150 iterations, learning rate 0.05, at most 15 leaves, min leaf size 30, L2 penalty 1.0, seed 42 |

These fixed settings are illustrative rather than tuned for maximum accuracy. No holdout-driven hyperparameter optimization was performed.

## Temporal split

Training labels must end no later than 2018; held-out decision origins start in 2019. Models fit once per horizon and information delay. This is conservative relative to training on labels from the first test origin. A row whose origin is before 2019 but whose label occurs after 2018 is excluded from training.

| Horizon | Inputs | Train rows | Test origin years | Test target years | Test rows |
|---|---|---:|---|---|---:|
| 1Y | Origin year | 3,743 | 2019–2023 | 2020–2024 | 1,029 |
| 1Y | Delayed 1Y | 3,534 | 2019–2023 | 2020–2024 | 1,029 |
| 3Y | Origin year | 3,325 | 2019–2021 | 2022–2024 | 611 |
| 3Y | Delayed 1Y | 3,116 | 2019–2021 | 2022–2024 | 611 |

The lagged training samples have fewer rows due to the extra year of history. Different horizons have different held-out origins and targets, so compare models *within* a horizon.

## Metrics and interpretation

For observed generation y and predicted generation p:

- MAE = mean(|p-y|), TWh. Each country-year row gets equal weight, but countries with higher generation can contribute larger absolute errors.
- RMSE = sqrt(mean((p-y)^2)), TWh. Penalizes large errors.
- RMSLE = sqrt(mean((log(1+p)-log(1+y))^2)), log units. Dampens scale and is defined for zeros.
- Bias = mean(p-y), TWh. Negative indicates average underforecasting.

All 16 model × horizon × information-delay results are retained in [metrics.csv](../results/metrics.csv). Gradient boosting gives the lowest MAE across both scenarios and horizons; Ridge has a small RMSLE advantage at the three-year horizon, and trend has a lower 1Y RMSE. These are descriptive differences, not evidence of statistical significance.

The Vietnam figure is a single illustrative country with repeated origin-year forecasts. It is not a performance guarantee or a selection criterion.

## Reproducibility and limitations

The supplied sources are revised snapshots, not archived as-of releases. The publication-delay experiment moves the entire feature-year record back one year, but does not eliminate potential revision bias or establish indicator-specific release schedules. Training labels may also reflect later revisions. No actual real-time results or 2025+ projections are claimed. No country-exclusion experiment, rolling-origin refit, prediction intervals, calibration or significance analysis was performed.

To extend the study, verify original upstream release information and data-construction code, then perform time-vintage validation and blocked rolling-origin evaluation. Quantify performance across country sizes and regions before drawing policy conclusions.
