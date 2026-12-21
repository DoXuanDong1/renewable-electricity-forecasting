"""Small invented fixtures exercise timing and metrics, not real performance."""
import unittest

import numpy as np
import pandas as pd

from src.forecast import (
    NONNEGATIVE, SIGNED, OTHER, FEATURES, TARGET,
    build_examples, validate_master, split_examples, fit_predict, metrics, to_levels,
)


def fixture():
    # Clearly synthetic test data; never used in the reported results.
    rows = []
    for c, mult in [("AAA", 1), ("BBB", 2), ("CCC", 3)]:
        for year in range(2007, 2025):
            if c == "AAA" and year == 2014:
                continue  # Tests exact-year joins rather than row offsets.
            row = dict(country_iso3=c, country_name=c, year=year)
            row.update({x: float(mult * (year - 2006)) for x in NONNEGATIVE + SIGNED + OTHER})
            rows.append(row)
    return pd.DataFrame(rows)


class TestForecast(unittest.TestCase):
    def test_exact_year_history_does_not_skip_gaps(self):
        d = build_examples(fixture(), 1, 0)
        row = d.query("country_iso3 == 'AAA' and origin_year == 2015").iloc[0]
        self.assertTrue(np.isnan(row.growth_1y))
        self.assertFalse(np.isnan(row.growth_3y))

    def test_lag_uses_previous_calendar_year(self):
        d = build_examples(fixture(), 3, 1)
        self.assertTrue((d.feature_year == d.origin_year - 1).all())
        self.assertTrue((d.target_year == d.origin_year + 3).all())
        row = d.query("country_iso3 == 'AAA' and origin_year == 2019").iloc[0]
        self.assertEqual(row.anchor_twh, 12.0)
        self.assertEqual(row.actual_twh, 16.0)
        self.assertFalse(any("target" in x or "label" in x for x in FEATURES))

    def test_future_mutation_cannot_change_origin_features(self):
        p = fixture()
        before = build_examples(p, 3, 0).query("origin_year == 2019").reset_index(drop=True)
        p.loc[p.year > 2019, TARGET] += 100
        after = build_examples(p, 3, 0).query("origin_year == 2019").reset_index(drop=True)
        pd.testing.assert_frame_equal(before[FEATURES], after[FEATURES])
        self.assertFalse(np.array_equal(before.actual_twh, after.actual_twh))

    def test_split_excludes_unavailable_training_labels(self):
        train, test = split_examples(build_examples(fixture(), 3, 0))
        self.assertLess(train.target_year.max(), test.origin_year.min())
        self.assertEqual(train.target_year.max(), 2018)
        self.assertEqual(test.origin_year.min(), 2019)

    def test_invalid_duplicate_rejected(self):
        p = fixture()
        with self.assertRaises(ValueError):
            validate_master(pd.concat([p, p.iloc[:1]], ignore_index=True))

    def test_zero_and_negative_growth_predictions(self):
        np.testing.assert_allclose(to_levels(np.array([0, 10]), np.array([-1, -10])), [0, 0])
        self.assertEqual(metrics([0, 1], [0, 1])["rmsle"], 0)
        self.assertEqual(metrics([0, 2], [2, 0])["mae_twh"], 2)

    def test_models_smoke(self):
        train, test = split_examples(build_examples(fixture(), 1, 0))
        preds = fit_predict(train, test, horizon=1, lag=0)
        self.assertEqual(set(preds), {"Persistence", "Historical trend", "Ridge", "Gradient boosting"})
        for values in preds.values():
            self.assertEqual(len(values), len(test))
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue((values >= 0).all())


if __name__ == "__main__":
    unittest.main()
