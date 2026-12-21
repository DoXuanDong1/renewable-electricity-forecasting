# Renewable Electricity Forecasting

**An empirical study of country-level renewable electricity generation, 2000–2024**

How accurately can historical electricity, technology capacity and economic indicators anticipate renewable generation one and three years ahead? This project evaluates simple benchmarks against machine-learning models and tests their sensitivity to delayed data availability.

| 5,192 | 209 | 25 years | 2 horizons |
| :---: | :---: | :---: | :---: |
| Country-year records | Country/economy codes | 2000–2024 | 1 and 3 years |

[Research design](docs/methodology.md) · [Data provenance](data/README.md) · [Detailed results](results/metrics.csv) · [Reproduce](#reproduce-the-study)

## Main finding

On held-out calendar years, gradient boosting achieved the lowest mean absolute error (MAE) at both horizons. Compared with a persistence forecast, MAE declined by **40.6%** at one year and **66.6%** at three years under the origin-year information assumption. Compared with the stronger historical-trend baseline, the improvements were 10.6% and 33.0%.

| Model | 1Y MAE (TWh) ↓ | 1Y RMSLE ↓ | 3Y MAE (TWh) ↓ | 3Y RMSLE ↓ |
|---|---:|---:|---:|---:|
| Persistence | 3.455 | 0.1157 | 8.581 | 0.2480 |
| Historical trend | 2.295 | 0.1147 | 4.273 | 0.2362 |
| Ridge regression | 4.388 | 0.1037 | 9.351 | **0.1964** |
| Gradient boosting | **2.052** | **0.1008** | **2.865** | 0.1966 |

**Evaluation:** 1,029 one-year and 611 three-year held-out country–origin pairs. Models are fitted using target years through 2018 and assessed on origins starting in 2019. Each horizon has a different test period. MAE measures absolute errors in TWh; RMSLE measures errors on log-transformed generation, reducing the dominance of large systems. The three-year RMSLE difference between Ridge and boosting is negligible in this experiment. The historical trend also has a slightly lower 1Y RMSE than boosting (9.662 vs 10.007 TWh).

![Grouped bar charts showing MAE and RMSLE for two forecasting horizons and two information-delay scenarios](results/figures/model_comparison.png)

**Timing matters.** Delaying all input features by one year increases gradient boosting MAE to 2.692 TWh (1Y) and 3.454 TWh (3Y). This is a sensitivity experiment using revised historical data, **not** verification of real-time forecast performance.

## Data and research design

The supplied Dataset v2 combines annual electricity and technology-level observations attributed to Ember with an earlier country-year panel containing economic and demographic fields. The analysis preserves missing values and checks the supplied forecasting labels against explicit country/year joins.

- **Target:** annual aggregate renewable electricity generation (TWh).
- **Predictors:** observed generation history, hydro/wind/solar installed capacity, technology mix, demand and selected macroeconomic indicators.
- **Benchmarks:** persistence and extrapolation of historical three-year log growth.
- **Models:** Ridge regression and histogram gradient boosting, predicting log-generation growth.
- **Validation:** fixed chronological holdout; no training label reaches the first held-out origin. Features are drawn from the origin year or an earlier year using exact calendar joins.

Hydrology and historical power-project pipeline features are unavailable and are excluded rather than fabricated. Full upstream release-vintage and construction records were not included.

### An illustrative country case: Vietnam

Vietnam is shown to illustrate that a lower pooled error does not ensure accuracy for every country or every year. Both fitted models miss some changes in reported generation; the lines are retrospective predictions at distinct decision origins, not future estimates or a continuous forecast path.

![Vietnam observed and retrospectively predicted renewable generation for one- and three-year horizons](results/figures/vietnam_case.png)

Source for both figures and tables: derived calculations from the supplied Renewable Electricity Q3 Dataset v2; see [source and licensing notes](data/README.md).

## Reproduce the study

Python **3.12** was used to run the original experiment. Dependencies are pinned in [requirements.txt](requirements.txt).

1. Clone or download this repository.
2. Obtain the supplied data snapshot (see [data instructions](data/README.md)). If you have the portfolio delivery bundle, keep the sibling `local-data/` directory.
3. In a terminal opened at the repository root:

```bash
python -m venv .venv
```

Activate the environment (Windows PowerShell: `.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`), then run:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.forecast --data-dir ../local-data --out results
```

For data stored in `data/local/`, replace `../local-data` with `data/local`. Tests run without the original dataset and use explicitly synthetic fixtures. The full experiment requires the original snapshot; source links alone cannot reconstruct the exact input files.

## Repository structure

```text
renewable-electricity-forecasting/
├── README.md
├── data/                 # Data access, sources and attribution
├── docs/                 # Methods, result interpretation, contribution notes
├── src/                  # Validation, features, models and chart generation
├── tests/                # Calendar joins, label timing and model smoke tests
├── results/              # Metrics, audit, split log and figures
├── .github/workflows/    # Automated unit-test workflow
├── .gitignore
└── requirements.txt
```

The raw input dataset is intentionally not included in the repository pending provenance and redistribution review. [Audit fingerprints](results/audit.json) identify the inputs used.

## Limitations and next steps

This is a **retrospective baseline study**, not a production forecasting tool, causal analysis, published paper or policy recommendation.

- Revised annual observations may not reflect the information available at a historical decision date. A one-year delay is only a proxy; archived releases and per-indicator publication dates are needed.
- The test includes previously observed countries; generalization to unseen countries has not been tested. No rolling-origin retraining, formal uncertainty intervals, or statistical significance tests were performed.
- 2024 has reduced country coverage (194 records); the horizon-specific evaluation populations and years differ.
- Missing hydrological observations and historical construction pipeline snapshots prevent testing these potentially valuable explanatory features.
- The results are pooled across country-year rows; additional evaluation by system size and region, and rolling-origin validation, would strengthen the study.

## Attribution and contributions

Electricity data are attributed to [Ember](https://ember-energy.org/data/yearly-electricity-data/). The supplied panel appears to use [World Development Indicators](https://databank.worldbank.org/source/world-development-indicators) for socioeconomic data; exact indicator IDs and vintages require confirmation. See [data provenance](data/README.md) for qualified source details and terms.

The supplied dataset is the original research input. A portfolio-ready forecasting implementation, tests, figures and documentation were subsequently developed with AI assistance and executed against that input. Individual research ownership and contributions should be recorded accurately; see [contribution notes](docs/contributions.md).
