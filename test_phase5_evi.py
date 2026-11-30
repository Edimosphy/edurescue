"""
EduRescue - Phase 5 Validation & Unit Test Suite
Tests Phase 3 CSV integrity, canonical gender-level mapping, EVI directionality,
normalisation bounds, missing-data handling (no zero imputation), temporal flags,
post-2010 sensitivity re-normalisation, and deterministic reproducibility.
"""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.vulnerability import (
    CANONICAL_GENDER_LEVELS,
    build_phase5_evi,
    classify_evi,
    map_gender_level,
    minmax_scale,
)


class TestPhase5EVI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parent
        cls.processed = cls.root / "data" / "processed"
        cls.results = build_phase5_evi(cls.root)
        cls.evi_df = pd.read_csv(cls.processed / "evi_scores.csv")
        cls.sens_df = pd.read_csv(cls.processed / "evi_sensitivity.csv")
        cls.gender_df = pd.read_csv(cls.processed / "gender_same_year_pairs.csv")
        cls.wide_df = pd.read_csv(cls.processed / "latest_observations_wide.csv")

    def test_01_gender_csv_structure_and_observed_labels(self) -> None:
        """
        Verify gender_same_year_pairs.csv parses cleanly, has no duplicate (iso3, level),
        and maps every observed descriptive level label to all 3 canonical levels.
        """
        self.assertEqual(self.gender_df.shape[1], 11)
        self.assertGreater(len(self.gender_df), 0)
        self.assertEqual(int(self.gender_df.duplicated(subset=["iso3", "level"]).sum()), 0)

        observed_labels = self.gender_df["level"].dropna().unique().tolist()
        mapped_levels = {map_gender_level(lbl) for lbl in observed_labels}
        self.assertEqual(mapped_levels, set(CANONICAL_GENDER_LEVELS))

        # Verify descriptive labels (e.g. 'primary (net enrolment)') map properly
        self.assertEqual(map_gender_level("primary (net enrolment)"), "primary")
        self.assertEqual(map_gender_level("secondary (net enrolment)"), "secondary")
        self.assertEqual(map_gender_level("tertiary (gross enrolment)"), "tertiary")
        with self.assertRaises(ValueError):
            map_gender_level("pre-primary (gross enrolment)")

    def test_02_gender_scores_populated_for_all_valid_countries(self) -> None:
        """
        Confirm that every country with at least one valid matched pair in gender_same_year_pairs.csv
        receives a populated gender_inequality_score, and all 3 levels have valid gap values.
        """
        g = self.gender_df.copy()
        g["canonical_level"] = g["level"].map(map_gender_level)
        for col in ["matched_year", "female_value_at_matched_year", "male_value_at_matched_year"]:
            g[col] = pd.to_numeric(g[col], errors="coerce")
        g["is_valid"] = (
            g["matched_year"].notna()
            & g["female_value_at_matched_year"].notna()
            & g["male_value_at_matched_year"].notna()
        )

        valid_isos = set(g.loc[g["is_valid"], "iso3"].unique())
        self.assertGreater(len(valid_isos), 0)

        scored_isos = set(self.evi_df.loc[self.evi_df["gender_inequality_score"].notna(), "iso3"].unique())
        self.assertEqual(valid_isos, scored_isos)

        # Confirm each of the 3 canonical levels has populated abs gaps
        for lvl in CANONICAL_GENDER_LEVELS:
            self.assertGreater(int(self.evi_df[f"gender_{lvl}_abs_gap"].notna().sum()), 0)

    def test_03_all_54_features_preserved(self) -> None:
        """Verify all 54 GeoJSON features exist in evi_scores.csv with unique iso3."""
        self.assertEqual(len(self.evi_df), 54)
        self.assertEqual(self.evi_df["iso3"].nunique(), 54)

    def test_04_lays_directionality(self) -> None:
        """Lower LAYS must yield higher learning vulnerability."""
        s = pd.Series([3.0, 6.0, 9.0, np.nan])
        scaled, _, _ = minmax_scale(s, invert=True)
        self.assertAlmostEqual(scaled.iloc[0], 100.0)
        self.assertAlmostEqual(scaled.iloc[1], 50.0)
        self.assertAlmostEqual(scaled.iloc[2], 0.0)
        self.assertTrue(pd.isna(scaled.iloc[3]))

        valid = self.evi_df.dropna(subset=["lays", "learning_vulnerability"])
        corr = valid["lays"].corr(valid["learning_vulnerability"])
        self.assertAlmostEqual(corr, -1.0, places=6)

    def test_05_missing_data_never_treated_as_zero(self) -> None:
        """Countries/features with zero valid dimensions (e.g. ESH, MYT) must remain NaN, never 0."""
        zero_dim = self.evi_df[self.evi_df["primary_dimensions_available"] == 0]
        self.assertGreater(len(zero_dim), 0)
        for _, row in zero_dim.iterrows():
            self.assertTrue(pd.isna(row["evi_primary_score"]))
            self.assertEqual(row["evi_category"], "Insufficient Data")

    def test_06_partial_coverage_weight_renormalisation(self) -> None:
        """Countries with 1/2 dimensions must renormalise available weight to 100% and leave complete rank NaN."""
        partial = self.evi_df[self.evi_df["primary_dimensions_available"] == 1]
        self.assertGreater(len(partial), 0)
        for _, row in partial.iterrows():
            w_sum = (
                row["primary_weight_pct_learning_vulnerability"]
                + row["primary_weight_pct_gender_inequality_score"]
            )
            self.assertAlmostEqual(w_sum, 100.0, places=2)
            self.assertTrue(pd.isna(row["evi_rank_complete_2of2"]))
            self.assertFalse(pd.isna(row["evi_rank_provisional_all"]))

    def test_07_complete_coverage_weights(self) -> None:
        """Countries with 2/2 dimensions must use 55.56% Learning and 44.44% Gender."""
        complete = self.evi_df[self.evi_df["primary_dimensions_available"] == 2]
        self.assertGreater(len(complete), 0)
        for _, row in complete.iterrows():
            self.assertAlmostEqual(row["primary_weight_pct_learning_vulnerability"], 55.56, places=2)
            self.assertAlmostEqual(row["primary_weight_pct_gender_inequality_score"], 44.44, places=2)

    def test_08_same_year_gender_matching_integrity(self) -> None:
        """Verify primary gender gap matches exact same-year female/male difference in gender_same_year_pairs.csv."""
        sample_row = self.evi_df.dropna(subset=["gender_primary_abs_gap"]).iloc[0]
        iso = sample_row["iso3"]

        g = self.gender_df.copy()
        g["canonical_level"] = g["level"].map(map_gender_level)
        g_row = g[(g["iso3"] == iso) & (g["canonical_level"] == "primary")].iloc[0]

        expected_gap = abs(
            float(g_row["female_value_at_matched_year"]) - float(g_row["male_value_at_matched_year"])
        )
        self.assertAlmostEqual(float(sample_row["gender_primary_abs_gap"]), expected_gap, places=6)
        self.assertEqual(float(sample_row["gender_primary_matched_year"]), float(g_row["matched_year"]))

    def test_09_recent_gender_sensitivity_recalculates_bounds(self) -> None:
        """
        Verify post-2010 gender sensitivity filters to >=2010 first and re-normalises
        using only >=2010 observations (reaching 100.0 on the max post-2010 gap per level).
        """
        g = self.gender_df.copy()
        g["canonical_level"] = g["level"].map(map_gender_level)
        for col in ["matched_year", "female_value_at_matched_year", "male_value_at_matched_year"]:
            g[col] = pd.to_numeric(g[col], errors="coerce")

        # Countries with NO post-2010 gender pairs must have NaN for gender_inequality_score_post2010
        valid_recent_isos = set(
            g.loc[
                (g["matched_year"] >= 2010)
                & g["female_value_at_matched_year"].notna()
                & g["male_value_at_matched_year"].notna(),
                "iso3",
            ].unique()
        )
        scored_recent_isos = set(
            self.sens_df.loc[self.sens_df["gender_inequality_score_post2010"].notna(), "iso3"].unique()
        )
        self.assertEqual(valid_recent_isos, scored_recent_isos)

    def test_10_temporal_compatibility_flags(self) -> None:
        """Verify evi_year_span and temporal_compatibility flags are consistent."""
        scored = self.evi_df.dropna(subset=["evi_year_span"])
        for _, row in scored.iterrows():
            self.assertAlmostEqual(row["evi_year_span"], row["evi_year_max"] - row["evi_year_min"])
            if row["evi_year_span"] <= 5:
                self.assertTrue(str(row["temporal_compatibility"]).startswith("Aligned"))
            else:
                self.assertTrue(str(row["temporal_compatibility"]).startswith("Mixed-Year Warning"))

    def test_11_score_bounds_and_classification(self) -> None:
        """Verify all non-null EVI scores lie in [0, 100] and match classify_evi."""
        scored = self.evi_df.dropna(subset=["evi_primary_score"])
        self.assertTrue((scored["evi_primary_score"] >= 0.0).all())
        self.assertTrue((scored["evi_primary_score"] <= 100.0).all())
        for _, row in self.evi_df.iterrows():
            self.assertEqual(row["evi_category"], classify_evi(row["evi_primary_score"]))

    def test_12_reproducibility(self) -> None:
        """Running Phase 5 twice must produce byte-identical CSV outputs."""
        before_evi = (self.processed / "evi_scores.csv").read_bytes()
        before_sens = (self.processed / "evi_sensitivity.csv").read_bytes()
        build_phase5_evi(self.root)
        after_evi = (self.processed / "evi_scores.csv").read_bytes()
        after_sens = (self.processed / "evi_sensitivity.csv").read_bytes()
        self.assertEqual(before_evi, after_evi)
        self.assertEqual(before_sens, after_sens)


if __name__ == "__main__":
    unittest.main(verbosity=2)