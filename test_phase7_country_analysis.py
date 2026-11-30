"""
EduRescue - Phase 7 Country-Level Analysis Test Suite (10 Tests)
Verifies:
  1. Country profiles for all 54 mapped GeoJSON features.
  2. Indicator verification classifications against indicator_registry.csv.
  3. Exact Phase 5 weight reproduction and exported-weight comparison across all scored countries.
  4. Reconstructed EVI score consistency within numerical tolerance.
  5. Partial EVI coverage (1/2) and missing values (0/2 never treated as zero).
  6. Strict separation of 2/2, 1/2, and 0/2 subregion comparison cohorts.
  7. Historical observations preserving actual years and missing gaps without interpolation.
  8. Exclusion of quarantined pre-primary observations from verified historical analysis.
  9. Mauritius (MUS) and Seychelles (SYC) unmapped-country profiles.
 10. Streamlit country-analysis page rendering without exceptions via AppTest.
"""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.country_analysis import (
    CONTRIBUTION_SUM_TOLERANCE,
    MIN_SUBREGION_COMPARABLE_PEERS,
    QUARANTINED_INDICATOR_ID,
    WEIGHT_PCT_TOLERANCE,
    build_country_profile,
    classify_indicator_metadata,
    get_country_historical_series,
    get_unmapped_country_profile,
    load_country_analysis_data,
)
from src.vulnerability import PRIMARY_RAW_WEIGHTS


class TestPhase7CountryAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parent
        cls.data = load_country_analysis_data(cls.root)

    def test_01_all_54_geo_countries_build_profiles(self) -> None:
        """1. Country profiles build cleanly for all 54 mapped GeoJSON features."""
        isos = self.data["evi"]["iso3"].tolist()
        self.assertEqual(len(isos), 54)
        for iso in isos:
            prof = build_country_profile(iso, self.data)
            self.assertEqual(prof["iso3"], iso)
            self.assertIn("contributions", prof)
            self.assertIn("subregion_context", prof)
            self.assertIn("evidence_summary", prof)

    def test_02_indicator_verification_classifications(self) -> None:
        """2. Indicator verification tiers match indicator_registry.csv metadata."""
        classified = classify_indicator_metadata(self.data["registry"])
        q_row = classified[classified["indicator_id"] == QUARANTINED_INDICATOR_ID].iloc[0]
        self.assertEqual(q_row["verification_tier"], "Quarantined from Analytical Use")

        prov_rows = classified[
            classified["unit_status"].astype(str).str.upper().str.startswith("PROVISIONAL")
        ]
        self.assertGreater(len(prov_rows), 0)
        for _, row in prov_rows.iterrows():
            self.assertNotEqual(row["verification_tier"], "Verified Definition & Unit")

    def test_03_exact_phase5_weight_reproduction_and_exported_comparison(self) -> None:
        """
        3. Independently calculated weights from PRIMARY_RAW_WEIGHTS must match exported
        primary_weight_pct_learning_vulnerability and primary_weight_pct_gender_inequality
        within WEIGHT_PCT_TOLERANCE for every scored country (both 2/2 and 1/2).
        """
        self.assertAlmostEqual(PRIMARY_RAW_WEIGHTS["learning_vulnerability"], 0.25)
        self.assertAlmostEqual(PRIMARY_RAW_WEIGHTS["gender_inequality_score"], 0.20)

        scored_isos = self.data["evi"][
            self.data["evi"]["primary_dimensions_available"] > 0
        ]["iso3"].tolist()
        self.assertGreater(len(scored_isos), 0)

        for iso in scored_isos:
            prof = build_country_profile(iso, self.data)
            c = prof["contributions"]
            self.assertTrue(
                c["weights_match_exported"],
                f"Weight mismatch for {iso}: calc=({c['calc_weight_pct_learning']}, {c['calc_weight_pct_gender']}) "
                f"vs exported=({c['exported_weight_pct_learning']}, {c['exported_weight_pct_gender']})",
            )
            self.assertLessEqual(
                abs(c["calc_weight_pct_learning"] - c["exported_weight_pct_learning"]),
                WEIGHT_PCT_TOLERANCE,
            )
            self.assertLessEqual(
                abs(c["calc_weight_pct_gender"] - c["exported_weight_pct_gender"]),
                WEIGHT_PCT_TOLERANCE,
            )
            if c["is_complete"]:
                self.assertAlmostEqual(c["learning_exact_weight"], 0.25 / 0.45, places=6)
                self.assertAlmostEqual(c["gender_exact_weight"], 0.20 / 0.45, places=6)

    def test_04_reconstructed_evi_score_consistency(self) -> None:
        """4. Reconstructed EVI score from dimension contributions matches exported evi_primary_score."""
        scored_isos = self.data["evi"][
            self.data["evi"]["evi_primary_score"].notna()
        ]["iso3"].tolist()
        self.assertGreater(len(scored_isos), 0)

        for iso in scored_isos:
            prof = build_country_profile(iso, self.data)
            c = prof["contributions"]
            self.assertTrue(
                c["sum_verified_within_tolerance"],
                f"Score mismatch for {iso}: reconstructed={c['reconstructed_score']} vs exported={c['exported_evi_score']}",
            )
            self.assertLessEqual(c["score_diff"], CONTRIBUTION_SUM_TOLERANCE)

    def test_05_partial_coverage_and_missing_values_never_zero(self) -> None:
        """5. Partial 1/2 coverage is flagged non-comparable to 2/2; 0/2 features remain NaN, never 0."""
        partial_isos = self.data["evi"][
            self.data["evi"]["primary_dimensions_available"] == 1
        ]["iso3"].tolist()
        self.assertGreater(len(partial_isos), 0)
        for iso in partial_isos:
            prof = build_country_profile(iso, self.data)
            c = prof["contributions"]
            self.assertTrue(c["is_partial"])
            self.assertFalse(c["is_complete"])
            self.assertIn("Not directly comparable", c["comparability_note"])
            self.assertIsNone(c["dominant_dimension"])

        for code in ["ESH", "MYT"]:
            prof = build_country_profile(code, self.data)
            self.assertTrue(pd.isna(prof["evi_row"]["evi_primary_score"]))
            self.assertFalse(prof["evidence_summary"]["has_evi"])
            self.assertEqual(len(prof["evidence_summary"]["candidate_focus_areas"]), 0)

    def test_06_subregion_cohorts_2of2_1of2_0of2_separated(self) -> None:
        """6. Subregion comparisons separate 2/2, 1/2, and 0/2 cohorts and omit ranks when peers < 3."""
        for iso in self.data["evi"]["iso3"].tolist():
            prof = build_country_profile(iso, self.data)
            ctx = prof["subregion_context"]
            n_2 = ctx["complete_2of2_stats"]["count"]
            n_1 = ctx["partial_1of2_stats"]["count"]
            n_0 = ctx["insufficient_0of2_count"]
            self.assertEqual(n_2 + n_1 + n_0, ctx["total_features_in_subregion"])

            # Verify disjoint ISO3 sets across the three cohort tables
            isos_2 = set(ctx["complete_2of2_peers_df"]["iso3"])
            isos_1 = set(ctx["partial_1of2_peers_df"]["iso3"])
            isos_0 = set(ctx["insufficient_0of2_peers_df"]["iso3"])
            self.assertEqual(len(isos_2 & isos_1), 0)
            self.assertEqual(len(isos_2 & isos_0), 0)
            self.assertEqual(len(isos_1 & isos_0), 0)

            if ctx["comparable_cohort_size"] < MIN_SUBREGION_COMPARABLE_PEERS:
                self.assertIsNone(ctx["comparable_cohort_rank"])
            else:
                self.assertIsNotNone(ctx["comparable_cohort_rank"])
                self.assertGreaterEqual(ctx["comparable_cohort_rank"], 1)
                self.assertLessEqual(ctx["comparable_cohort_rank"], ctx["comparable_cohort_size"])

    def test_07_historical_observations_preserve_years_and_gaps(self) -> None:
        """7. Historical series preserve exact reported years without interpolating or zero-filling gaps."""
        hist = get_country_historical_series(
            "TCD", "oos_children_total", self.data["obs_long"], self.data["registry"]
        )
        df = hist["observations_df"]
        self.assertGreater(hist["n_obs"], 0)
        self.assertEqual(df["year"].tolist(), sorted(df["year"].tolist()))

        raw_years = set(
            self.data["obs_long"][
                (self.data["obs_long"]["iso3"] == "TCD")
                & (self.data["obs_long"]["indicator_id"] == "oos_children_total")
            ]["year"]
            .dropna()
            .astype(int)
            .tolist()
        )
        self.assertEqual(set(df["year"].astype(int).tolist()), raw_years)

    def test_08_quarantined_observations_excluded_from_verified_analysis(self) -> None:
        """8. Quarantined pre_primary_age_UNVERIFIED is blocked from historical analytical series."""
        with self.assertRaises(ValueError):
            get_country_historical_series(
                "AGO", QUARANTINED_INDICATOR_ID, self.data["obs_long"], self.data["registry"]
            )

    def test_09_mus_and_syc_unmapped_country_profiles(self) -> None:
        """9. Mauritius (MUS) and Seychelles (SYC) profiles preserve raw observations without polygons."""
        for code in ["MUS", "SYC"]:
            u_prof = get_unmapped_country_profile(code, self.data["unmapped"], self.data["registry"])
            self.assertGreater(u_prof["total_observations"], 0)
            self.assertIn("no boundary polygon", u_prof["limitation_note"])
            self.assertFalse(u_prof["indicator_summary_df"].empty)

    def test_10_streamlit_country_analysis_page_renders(self) -> None:
        """10. pages/1_Country_Analysis.py renders in Streamlit AppTest without exceptions."""
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Installed Streamlit version does not include streamlit.testing.v1.AppTest")

        at = AppTest.from_file(str(self.root / "pages" / "1_Country_Analysis.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Country Analysis AppTest raised exception: {at.exception}")
        self.assertGreater(len(at.title), 0)
        self.assertIn("Country-Level Education Intelligence", at.title[0].value)


if __name__ == "__main__":
    unittest.main(verbosity=2)