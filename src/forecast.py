"""Fit fixed baselines and models with a chronological, label-safe split.

Run from the repository root: python -m src.forecast --data-dir ../local-data
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MASTER = "01_master_panel_technology_v2.csv"
SUPERVISED = {
    1: "03_forecasting_dataset_1y_v2.csv",
    3: "04_forecasting_dataset_3y_v2.csv",
}
TARGET = "renewable_generation_twh"
FIRST_TEST_ORIGIN = 2019
TRAIN_LABEL_CUTOFF = FIRST_TEST_ORIGIN - 1
RANDOM_STATE = 42

# Explicit allow-list. No target-year data, future project pipeline, country IDs,
# geography labels, or fields with unverified forward-looking content.
NONNEGATIVE = [
    TARGET, "renewable_capacity_gw", "electricity_demand_twh",
    "generation_twh_hydro", "generation_twh_wind", "generation_twh_solar",
    "capacity_gw_hydro", "capacity_gw_wind", "capacity_gw_solar",
    "gdp_per_capita_usd_2015", "population",
]
SIGNED = [
    "hydro_capacity_addition_gw", "wind_capacity_addition_gw",
    "solar_capacity_addition_gw",
]
OTHER = [
    "renewable_share_generation_pct", "hydro_capacity_share_pct",
    "wind_capacity_share_pct", "solar_capacity_share_pct", "gdp_growth_pct",
    "urban_population_pct", "electricity_access_pct",
    "gross_capital_formation_pct_gdp", "industry_value_added_pct_gdp",
]
FEATURES = [f"log1p_{x}" for x in NONNEGATIVE] + [
    f"signed_log_{x}" for x in SIGNED
] + OTHER + ["growth_1y", "growth_3y"]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_master(panel: pd.DataFrame) -> None:
    required = {"country_iso3", "year", "country_name", *NONNEGATIVE, *SIGNED, *OTHER}
    require(required <= set(panel.columns), f"Missing master fields: {required - set(panel.columns)}")
    require(not panel[["country_iso3", "year"]].isna().any().any(), "Missing country/year key")
    require(not panel.duplicated(["country_iso3", "year"]).any(), "Duplicate country/year key")
    require(not (panel[NONNEGATIVE] < 0).any().any(), "Negative value in nonnegative fields")
    require(not np.isinf(panel[NONNEGATIVE + SIGNED + OTHER].to_numpy(float)).any(), "Infinite master values")


def build_examples(panel: pd.DataFrame, horizon: int, lag: int) -> pd.DataFrame:
    """Exact country-year joins prevent row-shift errors across missing years.

    At decision origin t, use all features from feature year t-lag; labels are
    generation at t+h. The lag experiment is a publication-delay approximation.
    """
    require(horizon in SUPERVISED and lag in (0, 1), "Unsupported horizon or lag")
    validate_master(panel)
    p = panel.copy()
    key = ["country_iso3", "year"]
    history = p[key + [TARGET]].copy()
    for offset in (1, 3):
        prev = history.rename(columns={TARGET: f"generation_prev{offset}"})
        prev["year"] += offset
        p = p.merge(prev, on=key, how="left", validate="one_to_one")
        p[f"growth_{offset}y"] = np.log1p(p[TARGET]) - np.log1p(p[f"generation_prev{offset}"])
    for name in NONNEGATIVE:
        p[f"log1p_{name}"] = np.log1p(p[name])
    for name in SIGNED:
        p[f"signed_log_{name}"] = np.sign(p[name]) * np.log1p(np.abs(p[name]))

    anchors = p[["country_iso3", "country_name", "year", TARGET, *FEATURES]].rename(
        columns={"year": "feature_year", TARGET: "anchor_twh"}
    )
    anchors["origin_year"] = anchors["feature_year"] + lag
    anchors["target_year"] = anchors["origin_year"] + horizon
    # Restrict to decision origins that actually exist in the input panel.
    origin_keys = panel[key].rename(columns={"year": "origin_year"})
    anchors = anchors.merge(origin_keys, on=["country_iso3", "origin_year"], validate="one_to_one")
    labels = history.rename(columns={"year": "target_year", TARGET: "actual_twh"})
    examples = anchors.merge(labels, on=["country_iso3", "target_year"], validate="one_to_one")
    examples = examples.dropna(subset=["anchor_twh", "actual_twh"]).copy()
    examples["label_log_growth"] = np.log1p(examples["actual_twh"]) - np.log1p(examples["anchor_twh"])
    require((examples.feature_year == examples.origin_year - lag).all(), "Feature date mismatch")
    require((examples.target_year == examples.origin_year + horizon).all(), "Target date mismatch")
    return examples.sort_values(["origin_year", "country_iso3"]).reset_index(drop=True)


def validate_supervised(examples: pd.DataFrame, path: Path, horizon: int) -> dict:
    """Compare reconstructed primary labels and origin values with supplied CSV."""
    d = pd.read_csv(path)
    require(not d.duplicated(["country_iso3", "forecast_origin_year"]).any(), "Duplicate supervised keys")
    require((d.target_year - d.forecast_origin_year == horizon).all(), "Invalid supplied horizon")
    require(not d[["target_renewable_generation_twh", "renewable_generation_origin_twh", "target_log_growth"]].isna().any().any(), "Missing supplied labels")
    d = d.rename(columns={"forecast_origin_year": "origin_year"})
    require((d.forecast_horizon_years == horizon).all(), "Incorrect horizon field")
    for field in ("hydro_flow_anomaly_12m", "hydro_flow_anomaly_36m", "hydro_anomaly_x_hydro_exposure", "pipeline_wind_solar_construction_gw_due_h3"):
        require(d[field].isna().all(), f"Unexpected data in unavailable feature: {field}")
    for field in ("hydrology_available", "pipeline_vintage_available"):
        require(d[field].astype(str).str.lower().eq("false").all(), f"Unexpected availability: {field}")
    joined = examples.merge(d, on=["country_iso3", "origin_year", "target_year"], how="outer", indicator=True, validate="one_to_one")
    require(joined["_merge"].eq("both").all(), "Supervised dataset keys do not match reconstruction")
    for new, old in [("anchor_twh", "renewable_generation_origin_twh"), ("actual_twh", "target_renewable_generation_twh"), ("label_log_growth", "target_log_growth")]:
        require(np.allclose(joined[new], joined[old], rtol=1e-9, atol=1e-10), f"Label mismatch: {old}")
    return {"rows": len(d), "countries": int(d.country_iso3.nunique()), "labels_reconstructed": True}


def split_examples(examples: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = examples[examples.target_year <= TRAIN_LABEL_CUTOFF].copy()
    test = examples[examples.origin_year >= FIRST_TEST_ORIGIN].copy()
    require(len(train) > 0 and len(test) > 0, "Empty train/test split")
    require(train.target_year.max() < test.origin_year.min(), "Training label overlaps holdout origins")
    return train, test


def to_levels(anchor: np.ndarray, growth: np.ndarray) -> np.ndarray:
    return np.expm1(np.maximum(0, np.log1p(anchor) + growth))


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, horizon: int, lag: int) -> dict[str, np.ndarray]:
    anchor = test.anchor_twh.to_numpy()
    # Growth over 3 historical years, scaled to h+lag years; missing history -> no growth.
    growth = test.growth_3y.fillna(0).to_numpy() * (horizon + lag) / 3
    predictions = {"Persistence": anchor, "Historical trend": to_levels(anchor, growth)}
    estimators = {
        "Ridge": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=10.0)),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=30,
            learning_rate=0.05, l2_regularization=1.0, random_state=RANDOM_STATE
        ),
    }
    for name, estimator in estimators.items():
        estimator.fit(train[FEATURES], train.label_log_growth)
        predictions[name] = to_levels(anchor, estimator.predict(test[FEATURES]))
    for name, prediction in predictions.items():
        require(np.isfinite(prediction).all() and (prediction >= 0).all(), f"Invalid predictions: {name}")
    return predictions


def metrics(actual, predicted) -> dict[str, float]:
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    err = p - a
    return {
        "mae_twh": float(np.mean(np.abs(err))),
        "rmse_twh": float(np.sqrt(np.mean(err ** 2))),
        "rmsle": float(np.sqrt(np.mean((np.log1p(p) - np.log1p(a)) ** 2))),
        "bias_twh": float(np.mean(err)),
    }


def run(data_dir: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(data_dir / MASTER)
    validate_master(panel)
    long = pd.read_csv(data_dir / "02_ember_technology_long.csv")
    require(not long.duplicated(["country_iso3", "year", "technology"]).any(), "Duplicate technology keys")
    require(set(long.technology) == {"hydro", "wind", "solar"}, "Unexpected technology labels")
    audits = {
        "panel_rows": len(panel),
        "countries": int(panel.country_iso3.nunique()),
        "year_min": int(panel.year.min()),
        "year_max": int(panel.year.max()),
        "valid_generation_rows": int(panel[TARGET].notna().sum()),
        "technology_rows": len(long),
        "duplicate_country_year_keys": 0,
        "duplicate_technology_keys": 0,
        "supervised": {},
        "input_sha256": {p.name: digest(p) for p in sorted(data_dir.glob("*.csv"))},
    }
    scores, split_rows, case_rows = [], [], []
    for h in (1, 3):
        primary = build_examples(panel, h, 0)
        delayed = build_examples(panel, h, 1)
        audits["supervised"][str(h)] = validate_supervised(primary, data_dir / SUPERVISED[h], h)
        train0, test0 = split_examples(primary)
        train1, test1 = split_examples(delayed)
        keys = ["country_iso3", "origin_year", "target_year"]
        # Common holdout rows allow a paired primary/delay comparison.
        common = test0[keys].merge(test1[keys], on=keys, validate="one_to_one")
        for lag, train, original in [(0, train0, test0), (1, train1, test1)]:
            test = original.merge(common, on=keys, validate="one_to_one").sort_values(keys)
            require(len(test) > 0, "No common holdout rows")
            split_rows.append({
                "horizon": h, "publication_lag": lag, "train_rows": len(train),
                "train_target_max": int(train.target_year.max()), "test_rows_before_pairing": len(original),
                "test_rows": len(test), "test_countries": int(test.country_iso3.nunique()),
                "test_origin_min": int(test.origin_year.min()), "test_origin_max": int(test.origin_year.max()),
                "test_target_min": int(test.target_year.min()), "test_target_max": int(test.target_year.max()),
            })
            predictions = fit_predict(train, test, h, lag)
            for name, pred in predictions.items():
                scores.append({"horizon": h, "publication_lag": lag, "model": name, "n": len(test), **metrics(test.actual_twh, pred)})
                # Small illustrative case, not a country ranking or full dataset release.
                case = test.loc[test.country_iso3.eq("VNM"), ["country_iso3", "origin_year", "target_year", "actual_twh"]].copy()
                case["prediction_twh"] = pred[test.country_iso3.eq("VNM").to_numpy()]
                case["horizon"], case["publication_lag"], case["model"] = h, lag, name
                case_rows.append(case)
    pd.DataFrame(scores).to_csv(out / "metrics.csv", index=False, float_format="%.8f")
    pd.DataFrame(split_rows).to_csv(out / "splits.csv", index=False)
    pd.concat(case_rows).to_csv(out / "vietnam_case.csv", index=False, float_format="%.8f")
    coverage_cols = NONNEGATIVE + SIGNED + OTHER
    pd.DataFrame({"field": coverage_cols, "coverage_pct": [100 * panel[c].notna().mean() for c in coverage_cols]}).to_csv(out / "coverage.csv", index=False, float_format="%.4f")
    (out / "audit.json").write_text(json.dumps(audits, indent=2) + "\n", encoding="utf-8")
    # A separate module consumes only exported results, not raw records.
    from src.visualize import make_figures
    make_figures(out)
    print(pd.DataFrame(scores).round(4).to_string(index=False))
    print(f"\nSaved validated results to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/local"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        run(args.data_dir, args.out)
    except FileNotFoundError as exc:
        parser.exit(2, f"Missing data: {exc.filename}. See data/README.md.\n")


if __name__ == "__main__":
    main()
