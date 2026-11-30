"""
EduRescue - Phase 8 Intervention Recommendation Engine Test Suite (21 Tests)
Verifies:
  1. Complete 2/2 EVI country recommendations & observed evidence signals.
  2. Partial 1/2 EVI country recommendations.
  3. Insufficient 0/2 EVI country handling (zero fabricated recommendations).
  4. Missing values never treated as zero.
  5. Quarantined indicators cannot trigger recommendations.
  6. Provisional indicators remain clearly labelled (unit_verified=False respected).
  7. Out-of-school counts are contextual only and never misrepresented as rates.
  8. Provisional no_formal_education_share stays sensitivity/assessment-only (not current school-age exclusion).
  9. Pre-primary unverified data cannot trigger primary recommendations.
 10. Every candidate recommendation has traceable evidence and required fields.
 11. Evidence values and actual country observation years match evi_scores.csv.
 12. Recommendations are deterministic and reproducible.
 13. No invented effectiveness percentages, budgets/costs, or beneficiary counts.
 14. Dominant EVI dimension alone + small gender gap cannot trigger a candidate programme.
 15. Temporally isolated observations (LAYS and gender gaps outside peer window) cannot trigger programmes.
 16. Leave-one-out temporal median excludes the target country and enforces the 5-other-peer minimum.
 17. Streamlit Phase 8 page (pages/2_Intervention_Recommendations.py) loads with clickmode='event+select'.
 18. Main dashboard (app.py) country selection updates st.session_state["selected_iso3"] and syncs with Phase 8 page.
 19. Filtered-out countries on app.py suppress recommendations and show filter notice.
 20. Plotly choropleth click selection helper and figure trace locations resolve ISO3 codes accurately.
 21. Missing (ESH, MYT) and filtered-out map features cannot trigger false recommendations.
"""

import json
import re
import unittest
from pathlib import Path
import pandas as pd

from src.country_analysis import QUARANTINED_INDICATOR_ID, load_country_analysis_data
from src.interventions import (
    CANDIDATE_DISCLAIMER,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    _evaluate_temporal_median,
    generate_country_recommendations,
    resolve_map_click_selection,
)
from src.visualizations import build_evi_choropleth


REQUIRED_REC_FIELDS = {
    "country",
    "iso3",
    "intervention_name",
    "intervention_category",
    "rationale",
    "supporting_indicators",
    "observed_values",
    "observation_years",
    "evidence_classification",
    "evidence_strength_label",
    "evidence_signal_score",
    "evidence_signal_formula",
    "why_relevant",
    "missing_information",
    "implementation_preconditions",
    "local_validation_checks",
    "suggested_monitoring_outcomes",
    "disclaimer",
}


class TestPhase8Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parent
        cls.data = load_country_analysis_data(cls.root)
        cls.evi_df = cls.data["evi"]
        cls.valid_isos = set(cls.evi_df["iso3"].tolist())
        cls.scored_isos = set(
            cls.evi_df.loc[cls.evi_df["evi_primary_score"].notna(), "iso3"].tolist()
        )
        with (cls.root / "data" / "raw" / "custom_geo.json").open("r", encoding="utf-8") as f:
            cls.geojson = json.load(f)

    def test_01_complete_2of2_country_recommendations(self) -> None:
        """1. Country with complete 2/2 EVI evidence (e.g., TCD) receives traceable candidate interventions."""
        res = generate_country_recommendations("TCD", self.data)
        self.assertEqual(res["status"], "recommendations_generated")
        self.assertEqual(res["primary_dimensions_available"], 2)
        self.assertGreater(len(res["observed_evidence_signals"]), 0)
        self.assertGreater(len(res["recommendations"]), 0)
        for rec in res["recommendations"]:
            self.assertTrue(REQUIRED_REC_FIELDS.issubset(set(rec.keys())))
            self.assertEqual(rec["iso3"], "TCD")
            self.assertEqual(rec["disclaimer"], CANDIDATE_DISCLAIMER)

    def test_02_partial_1of2_country_recommendations(self) -> None:
        """2. Country with partial 1/2 EVI evidence uses only available dimensions."""
        partial_isos = self.evi_df[
            self.evi_df["primary_dimensions_available"] == 1
        ]["iso3"].tolist()
        self.assertGreater(len(partial_isos), 0)

        for iso in partial_isos:
            res = generate_country_recommendations(iso, self.data)
            self.assertEqual(res["primary_dimensions_available"], 1)
            row = self.evi_df[self.evi_df["iso3"] == iso].iloc[0]
            if pd.isna(row["lays"]):
                for rec in res["recommendations"]:
                    self.assertNotIn("lays", rec["supporting_indicators"])

    def test_03_insufficient_0of2_country_handling(self) -> None:
        """3. Countries with insufficient 0/2 evidence (ESH, MYT) receive zero fabricated recommendations."""
        for code in ["ESH", "MYT"]:
            res = generate_country_recommendations(code, self.data)
            self.assertEqual(res["status"], "insufficient_evidence")
            self.assertEqual(res["status_message"], INSUFFICIENT_EVIDENCE_MESSAGE)
            self.assertEqual(res["recommendations"], [])
            self.assertEqual(res["assessment_investigation_options"], [])
            self.assertEqual(res["contextual_indicators"], [])

    def test_04_missing_values_never_treated_as_zero(self) -> None:
        """4. Missing EVI scores and missing indicators remain NaN and never trigger 0-based claims."""
        for code in ["ESH", "MYT"]:
            res = generate_country_recommendations(code, self.data)
            self.assertTrue(pd.isna(res["evi_primary_score"]))
            self.assertEqual(len(res["recommendations"]), 0)

    def test_05_quarantined_indicators_cannot_trigger_recommendations(self) -> None:
        """5. Quarantined pre_primary_age_UNVERIFIED never appears as a supporting trigger."""
        for iso in self.evi_df["iso3"].tolist():
            res = generate_country_recommendations(iso, self.data)
            for rec in res["recommendations"]:
                joined_inds = " ".join(rec["supporting_indicators"])
                self.assertNotIn(QUARANTINED_INDICATOR_ID, joined_inds)
                self.assertNotIn("UNVERIFIED", joined_inds)

    def test_06_provisional_indicators_remain_labelled(self) -> None:
        """6. All recommendations disclose provisional unit status rather than claiming verified units."""
        res = generate_country_recommendations("TCD", self.data)
        for rec in res["recommendations"]:
            self.assertIn("PROVISIONAL", rec["evidence_classification"].upper())
            self.assertNotIn("independently verified", rec["evidence_classification"].lower())

    def test_07_out_of_school_counts_contextual_only_not_rates(self) -> None:
        """7. Out-of-school counts sit in contextual_indicators/assessment options, never as rates."""
        res = generate_country_recommendations("TCD", self.data)
        for rec in res["recommendations"]:
            self.assertNotIn("oos_children_total", " ".join(rec["supporting_indicators"]))

        oos_ctx = [
            c for c in res["contextual_indicators"]
            if "oos_children_total" in c["indicator"]
        ]
        self.assertEqual(len(oos_ctx), 1)
        self.assertIn("NOT a rate", oos_ctx[0]["observed_value"])

    def test_08_provisional_no_formal_education_stays_sensitivity_only(self) -> None:
        """8. Provisional no_formal_education_share stays sensitivity/assessment-only and never infers school-age exclusion."""
        res = generate_country_recommendations("TCD", self.data)
        for rec in res["recommendations"]:
            self.assertNotIn("no_formal_education_share", " ".join(rec["supporting_indicators"]))

        nfe_ctx = [
            c for c in res["contextual_indicators"]
            if c["indicator"] == "no_formal_education_share"
        ]
        self.assertEqual(len(nfe_ctx), 1)
        self.assertIn("Sensitivity-Only Provisional Proxy", nfe_ctx[0]["classification"])
        self.assertIn("must not be inferred to measure current school-age exclusion", nfe_ctx[0]["analytical_limitation"])

    def test_09_pre_primary_unverified_cannot_trigger_primary_recommendations(self) -> None:
        """9. No recommendation category or trigger is driven by pre-primary unverified data."""
        for iso in self.evi_df["iso3"].tolist():
            res = generate_country_recommendations(iso, self.data)
            for rec in res["recommendations"]:
                self.assertNotIn("pre-primary", rec["intervention_name"].lower())
                self.assertNotIn("early childhood", rec["intervention_category"].lower())

    def test_10_traceable_evidence_and_gender_level_specificity(self) -> None:
        """10. Gender recommendations preserve level specificity and M-F direction without generalising."""
        res = generate_country_recommendations("TCD", self.data)
        gender_recs = [
            r for r in res["recommendations"]
            if r["intervention_category"] == "Gender-responsive education access and retention"
        ]
        self.assertGreater(len(gender_recs), 0)
        for g_rec in gender_recs:
            self.assertTrue(
                any(lvl in g_rec["intervention_name"] for lvl in ["Primary", "Secondary", "Tertiary"])
            )
            self.assertIn("M - F =", g_rec["observed_values"])

    def test_11_evidence_values_and_years_preserved_correctly(self) -> None:
        """11. Observed values and country-specific years match evi_scores.csv exactly."""
        row = self.evi_df[self.evi_df["iso3"] == "CAF"].iloc[0]
        res = generate_country_recommendations("CAF", self.data)

        learn_recs = [r for r in res["recommendations"] if "lays" in r["supporting_indicators"]]
        self.assertEqual(len(learn_recs), 1)
        self.assertEqual(learn_recs[0]["observation_years"], [int(row["lays_year"])])
        self.assertIn(f"{float(row['lays']):.2f}", learn_recs[0]["observed_values"])

        prim_recs = [r for r in res["recommendations"] if "Primary" in r["intervention_name"]]
        if prim_recs:
            self.assertEqual(prim_recs[0]["observation_years"], [int(row["gender_primary_matched_year"])])

    def test_12_deterministic_and_reproducible(self) -> None:
        """12. Repeated calls for the same country produce identical outputs."""
        r1 = generate_country_recommendations("NER", self.data)
        r2 = generate_country_recommendations("NER", self.data)
        self.assertEqual(r1, r2)

    def test_13_no_invented_effectiveness_costs_or_beneficiaries(self) -> None:
        """13. Outputs contain no fabricated effectiveness percentages, dollar budgets, or beneficiary counts."""
        forbidden_patterns = [
            r"\$\s?\d+",
            r"\bUSD\b",
            r"effective by \d+%",
            r"reduces .* by \d+%",
            r"increases .* by \d+%",
            r"\d+\s+beneficiaries",
        ]
        for iso in ["TCD", "CAF", "NER", "NGA"]:
            res = generate_country_recommendations(iso, self.data)
            blob = str(res["recommendations"])
            for pat in forbidden_patterns:
                self.assertIsNone(
                    re.search(pat, blob, flags=re.IGNORECASE),
                    f"Forbidden fabricated claim matched '{pat}' for {iso}",
                )

    def test_14_dominant_dimension_alone_and_small_gender_gap_cannot_trigger_programme(self) -> None:
        """
        14. Even when Gender is the dominant EVI contributor (Learning vulnerability = 0),
        a small gender gap below the leave-one-out peer median must NOT trigger a candidate programme,
        and assessment options must remain available instead.
        """
        fake_data = {k: v.copy() for k, v in self.data.items()}
        mask = fake_data["evi"]["iso3"] == "TCD"
        fake_data["evi"].loc[mask, "lays"] = 9.0
        fake_data["evi"].loc[mask, "learning_vulnerability"] = 0.0
        fake_data["evi"].loc[mask, "gender_primary_abs_gap"] = 0.2
        fake_data["evi"].loc[mask, "gender_primary_signed_gap"] = 0.2
        fake_data["evi"].loc[mask, "gender_primary_matched_year"] = 2018.0
        fake_data["evi"].loc[mask, "gender_secondary_abs_gap"] = 0.0
        fake_data["evi"].loc[mask, "gender_tertiary_abs_gap"] = 0.0
        fake_data["evi"].loc[mask, "gender_inequality_score"] = 2.0

        res = generate_country_recommendations("TCD", fake_data)
        self.assertEqual(res["status"], "assessment_only")
        self.assertEqual(res["recommendations"], [])
        self.assertGreater(len(res["assessment_investigation_options"]), 0)

        comp_signals = [
            s for s in res["observed_evidence_signals"]
            if "Composition" in s["dimension"]
        ]
        self.assertEqual(len(comp_signals), 1)
        self.assertIn("Gender Inequality", comp_signals[0]["observed_value"])

    def test_15_temporally_isolated_observations_cannot_trigger_programme(self) -> None:
        """
        15. Compute an isolated year guaranteed to lie 25 years earlier than the actual minimum
        observed year across all peer countries in evi_scores.csv. Neither low LAYS nor large
        gender gaps in that isolated year may trigger a programme recommendation, and temporal
        assessment options must be generated instead.
        """
        fake_data = {k: v.copy() for k, v in self.data.items()}
        evi = fake_data["evi"]
        others = evi[evi["iso3"] != "TCD"]

        year_cols = [
            "lays_year",
            "gender_primary_matched_year",
            "gender_secondary_matched_year",
            "gender_tertiary_matched_year",
        ]
        observed_min_year = int(
            pd.concat([pd.to_numeric(others[c], errors="coerce") for c in year_cols]).dropna().min()
        )
        isolated_year = float(observed_min_year - 25)

        mask = evi["iso3"] == "TCD"
        evi.loc[mask, "lays_year"] = isolated_year
        evi.loc[mask, "gender_primary_matched_year"] = isolated_year
        evi.loc[mask, "gender_primary_abs_gap"] = 30.0
        evi.loc[mask, "gender_secondary_matched_year"] = isolated_year
        evi.loc[mask, "gender_secondary_abs_gap"] = 25.0
        evi.loc[mask, "gender_tertiary_matched_year"] = isolated_year
        evi.loc[mask, "gender_tertiary_abs_gap"] = 15.0

        res = generate_country_recommendations("TCD", fake_data)
        self.assertEqual(res["status"], "assessment_only")
        self.assertEqual(res["recommendations"], [])

        reasons = [opt["reason"] for opt in res["assessment_investigation_options"]]
        self.assertTrue(any("Temporally limited" in r and "lays" not in r.lower() or "Temporally limited" in r for r in reasons))
        self.assertTrue(any("Temporally limited" in opt["reason"] and "lays" in opt["supporting_indicator"] for opt in res["assessment_investigation_options"]))
        self.assertTrue(any("Temporally limited" in opt["reason"] and "Primary" in opt["supporting_indicator"] for opt in res["assessment_investigation_options"]))

    def test_16_leave_one_out_temporal_median_excludes_target_country(self) -> None:
        """
        16. Dedicated leave-one-out verification:
          - Target country is never counted among its own peers.
          - 5 qualifying OTHER countries permit comparison and yield the exact peer-only median.
          - 4 qualifying OTHER countries fail the minimum threshold and mark comparison temporally limited.
        """
        # Case A: Target + 5 other countries in 2020 -> 5 peers qualify -> comparable
        df_5_peers = pd.DataFrame(
            {
                "iso3": ["TGT", "P01", "P02", "P03", "P04", "P05"],
                "lays": [2.0, 4.0, 5.0, 6.0, 8.0, 10.0],
                "lays_year": [2020, 2020, 2020, 2020, 2020, 2020],
            }
        )
        res_5 = _evaluate_temporal_median(
            evi_df=df_5_peers,
            value_col="lays",
            year_col="lays_year",
            target_year=2020,
            target_iso3="TGT",
        )
        self.assertTrue(res_5["temporally_comparable"])
        self.assertEqual(res_5["cohort_count"], 5)  # Target excluded (6 total - 1 target = 5)
        # Median of [4.0, 5.0, 6.0, 8.0, 10.0] is 6.0 (if TGT=2.0 were included, median would be 5.5)
        self.assertAlmostEqual(res_5["cohort_median"], 6.0)

        # Case B: Target + 4 other countries in 2020 -> only 4 peers -> NOT comparable
        df_4_peers = df_5_peers.iloc[:5].copy()
        res_4 = _evaluate_temporal_median(
            evi_df=df_4_peers,
            value_col="lays",
            year_col="lays_year",
            target_year=2020,
            target_iso3="TGT",
        )
        self.assertFalse(res_4["temporally_comparable"])
        self.assertEqual(res_4["cohort_count"], 4)
        self.assertTrue(pd.isna(res_4["cohort_median"]))

    def test_17_phase8_page_renders_with_clickmode_event_select(self) -> None:
        """17. pages/2_Intervention_Recommendations.py loads and configures clickmode='event+select'."""
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Installed Streamlit version does not include streamlit.testing.v1.AppTest")

        at = AppTest.from_file(
            str(self.root / "pages" / "2_Intervention_Recommendations.py"),
            default_timeout=30,
        )
        at.run()
        self.assertFalse(at.exception, f"Phase 8 AppTest raised exception: {at.exception}")
        self.assertGreater(len(at.title), 0)
        self.assertIn("Intervention Recommendations", at.title[0].value)

        self.assertGreater(len(at.get("plotly_chart")), 0)
        chart_el = at.get("plotly_chart")[0]
        spec_dict = json.loads(chart_el.proto.spec)
        self.assertEqual(spec_dict["layout"].get("clickmode"), "event+select")

    def test_18_main_dashboard_selection_syncs_with_phase8_page(self) -> None:
        """
        18. Main dashboard (app.py) sets clickmode='event+select', updates st.session_state['selected_iso3']
        on country selection, and Phase 8 page reads and synchronises that exact ISO3.
        """
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Installed Streamlit version does not include streamlit.testing.v1.AppTest")

        at_main = AppTest.from_file(str(self.root / "app.py"), default_timeout=30)
        at_main.run()
        self.assertFalse(at_main.exception, f"Main app.py raised exception: {at_main.exception}")

        main_map_el = at_main.get("plotly_chart")[0]
        main_spec = json.loads(main_map_el.proto.spec)
        self.assertEqual(main_spec["layout"].get("clickmode"), "event+select")

        at_main.selectbox[0].set_value("NER").run()
        self.assertFalse(at_main.exception)
        self.assertEqual(at_main.session_state["selected_iso3"], "NER")

        at_p8 = AppTest.from_file(
            str(self.root / "pages" / "2_Intervention_Recommendations.py"),
            default_timeout=30,
        )
        at_p8.session_state["selected_iso3"] = at_main.session_state["selected_iso3"]
        at_p8.run()
        self.assertFalse(at_p8.exception)
        self.assertEqual(at_p8.session_state["selected_iso3"], "NER")
        self.assertEqual(at_p8.selectbox[0].value, "NER")

    def test_19_filtered_out_country_suppresses_recommendations_on_main_dashboard(self) -> None:
        """19. When sidebar filters exclude the selected country on app.py, recommendations are suppressed."""
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Installed Streamlit version does not include streamlit.testing.v1.AppTest")

        at_main = AppTest.from_file(str(self.root / "app.py"), default_timeout=30)
        at_main.session_state["selected_iso3"] = "TCD"
        at_main.run()
        at_main.sidebar.multiselect[0].set_value([]).run()
        self.assertFalse(at_main.exception)
        warning_texts = [w.value for w in at_main.warning]
        self.assertTrue(
            any("currently excluded by your active sidebar filters" in txt for txt in warning_texts)
        )

    def test_20_plotly_choropleth_traces_and_click_resolver(self) -> None:
        """20. Real build_evi_choropleth trace locations match GeoJSON ISO3s and resolve_map_click_selection works."""
        fig = build_evi_choropleth(self.evi_df, self.geojson, color_mode="score")
        fig.update_layout(clickmode="event+select")
        self.assertEqual(fig.layout.clickmode, "event+select")

        all_trace_locs = set()
        for tr in fig.data:
            all_trace_locs.update(tr.locations)
        self.assertEqual(all_trace_locs, self.valid_isos)
        self.assertIn("TCD", all_trace_locs)

        click_res = resolve_map_click_selection(
            selection_event={"selection": {"points": [{"location": "TCD"}]}},
            valid_isos=self.valid_isos,
            scored_isos=self.scored_isos,
            filtered_isos=self.valid_isos,
        )
        self.assertTrue(click_res["has_selection"])
        self.assertEqual(click_res["iso3"], "TCD")
        self.assertEqual(click_res["status"], "valid_scored")

    def test_21_missing_and_filtered_out_map_clicks_cannot_trigger_false_recommendations(self) -> None:
        """21. Clicking Insufficient Data (ESH) or Filtered-Out (CAF) map polygons suppresses recommendations."""
        esh_click = resolve_map_click_selection(
            selection_event={"selection": {"points": [{"location": "ESH"}]}},
            valid_isos=self.valid_isos,
            scored_isos=self.scored_isos,
            filtered_isos=self.valid_isos,
        )
        self.assertEqual(esh_click["status"], "insufficient_data")
        esh_recs = generate_country_recommendations(esh_click["iso3"], self.data)
        self.assertEqual(esh_recs["recommendations"], [])
        self.assertEqual(esh_recs["status_message"], INSUFFICIENT_EVIDENCE_MESSAGE)

        caf_click = resolve_map_click_selection(
            selection_event={"selection": {"points": [{"location": "CAF"}]}},
            valid_isos=self.valid_isos,
            scored_isos=self.scored_isos,
            filtered_isos={"TCD"},
        )
        self.assertEqual(caf_click["status"], "filtered_out")
        caf_recs = generate_country_recommendations(
            caf_click["iso3"], self.data, is_filtered_out=True
        )
        self.assertEqual(caf_recs["recommendations"], [])
        self.assertEqual(caf_recs["status"], "filtered_out")


if __name__ == "__main__":
    unittest.main(verbosity=2)
