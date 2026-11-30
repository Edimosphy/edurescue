"""
EduRescue - Phase 10 Impact Estimation & Monitoring Test Suite (16 Tests)
"""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.country_analysis import load_country_analysis_data
from src.impact_analysis import (
    NO_ALLOCATION_MESSAGE,
    PROJECTION_DISCLAIMER,
    build_baseline_vs_projected_chart,
    estimate_country_projected_impact,
    get_country_baseline_indicators,
    load_monitoring_streams,
    record_actual_reported_outcome,
)
from src.optimizer import (
    confirm_allocation_deployment,
    optimize_resource_allocation,
    save_scenario_run,
)
from src.resource_mapping import (
    CATEGORY_GENDER,
    CATEGORY_LEARNING,
    CONTRIBUTION_STATUS_PENDING,
    append_contribution_to_registry,
    authorize_contribution_verification,
    collect_and_rank_opportunities_by_category,
    create_contribution_record,
    match_and_select_top_n_opportunities,
)


class TestPhase10Impact(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parent
        cls.data = load_country_analysis_data(cls.root)
        cls.evi_df = cls.data["evi"]
        cls.opp_bundle = collect_and_rank_opportunities_by_category(cls.data)
        cls.ranked_by_cat = cls.opp_bundle["ranked_by_category"]

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="edurescue_p10_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_confirmed_deployment(self, suffix: str = "1") -> dict:
        pending = create_contribution_record(
            contributor_name=f"Donor {suffix}",
            resource_type="Foundational Learning Programme Grant",
            quantity=1000.0,
            availability_date="2026-11-30",
            provenance_source=f"MoU #{suffix}",
            record_status=CONTRIBUTION_STATUS_PENDING,
            verification_evidence=f"MoU_{suffix}.pdf",
        )
        append_contribution_to_registry(self.temp_dir, pending)
        verified = authorize_contribution_verification(
            project_root=self.temp_dir,
            contribution_id=pending["contribution_id"],
            authorized_by="Finance Lead",
            verification_notes="Verified.",
        )
        sel = match_and_select_top_n_opportunities(verified, self.ranked_by_cat, top_n=1)
        opt = optimize_resource_allocation(verified, sel["selected_df"])
        rec0 = opt["allocations_df"].iloc[0].to_dict()
        return confirm_allocation_deployment(
            project_root=self.temp_dir,
            allocation_record=rec0,
            deployment_evidence=f"Receipt_{suffix}.pdf",
            confirmed_by="Director",
            deployment_date="2026-11-30",
        )

    def test_01_baseline_indicators_extracted_accurately(self) -> None:
        base = get_country_baseline_indicators("TCD", self.evi_df)
        row = self.evi_df[self.evi_df["iso3"] == "TCD"].iloc[0]
        self.assertEqual(base["iso3"], "TCD")
        self.assertAlmostEqual(base["lays"], float(row["lays"]))
        self.assertAlmostEqual(base["evi_primary_score"], float(row["evi_primary_score"]))
        self.assertFalse(base["baseline_table_df"].empty)

    def test_02_missing_baseline_values_never_treated_as_zero(self) -> None:
        for code in ("ESH", "MYT"):
            base = get_country_baseline_indicators(code, self.evi_df)
            self.assertTrue(pd.isna(base["lays"]))
            self.assertTrue(pd.isna(base["gender_inequality_score"]))
            impact = estimate_country_projected_impact(
                base,
                [
                    {
                        "iso3": code,
                        "scenario_id": "SCEN-TEST",
                        "intervention_category": CATEGORY_LEARNING,
                        "allocated_quantity": 50,
                        "allocation_share_pct": 50.0,
                    }
                ],
            )
            self.assertTrue(impact["projections_df"]["PROJECTED LAYS (yrs)"].isna().all())
            self.assertTrue(impact["projections_df"]["PROJECTED Gender Ineq (0–100)"].isna().all())

    def test_03_no_allocation_returns_exact_message_and_no_default_fabrication(self) -> None:
        base = get_country_baseline_indicators("TCD", self.evi_df)
        impact = estimate_country_projected_impact(base, [])
        self.assertFalse(impact["has_any_allocation"])
        self.assertEqual(impact["status"], "no_allocation")
        self.assertEqual(impact["status_message"], NO_ALLOCATION_MESSAGE)
        self.assertTrue(impact["projections_df"].empty)

    def test_04_missing_or_different_iso3_records_strictly_excluded(self) -> None:
        """Records with missing/blank/NaN iso3 or another country's iso3 must never be assumed to match."""
        base_tcd = get_country_baseline_indicators("TCD", self.evi_df)
        bad_iso_records = [
            {
                "scenario_id": "SCEN-001",
                "intervention_category": CATEGORY_LEARNING,
                "allocated_quantity": 100,
                "allocation_share_pct": 100.0,
            },
            {
                "iso3": None,
                "scenario_id": "SCEN-001",
                "intervention_category": CATEGORY_LEARNING,
                "allocated_quantity": 100,
                "allocation_share_pct": 100.0,
            },
            {
                "iso3": np.nan,
                "scenario_id": "SCEN-001",
                "intervention_category": CATEGORY_LEARNING,
                "allocated_quantity": 100,
                "allocation_share_pct": 100.0,
            },
            {
                "iso3": "   ",
                "scenario_id": "SCEN-001",
                "intervention_category": CATEGORY_LEARNING,
                "allocated_quantity": 100,
                "allocation_share_pct": 100.0,
            },
            {
                "iso3": "NER",
                "scenario_id": "SCEN-001",
                "intervention_category": CATEGORY_LEARNING,
                "allocated_quantity": 100,
                "allocation_share_pct": 100.0,
            },
        ]
        impact = estimate_country_projected_impact(base_tcd, bad_iso_records)
        self.assertFalse(impact["has_any_allocation"])
        self.assertEqual(impact["status_message"], NO_ALLOCATION_MESSAGE)

    def test_05_selected_scenario_excludes_other_and_missing_scenario_ids(self) -> None:
        """When target_scenario_id is selected, ONLY exact matches are included; missing scenario_id is excluded."""
        base_tcd = get_country_baseline_indicators("TCD", self.evi_df)
        records = [
            {
                "iso3": "TCD",
                "scenario_id": "SCEN-AAA",
                "intervention_category": CATEGORY_LEARNING,
                "allocated_quantity": 25,
                "allocation_share_pct": 25.0,
            },
            {
                "iso3": "TCD",
                "scenario_id": "SCEN-BBB",
                "intervention_category": CATEGORY_LEARNING,
                "allocated_quantity": 40,
                "allocation_share_pct": 40.0,
            },
            {
                "iso3": "TCD",
                "scenario_id": None,
                "intervention_category": CATEGORY_LEARNING,
                "allocated_quantity": 35,
                "allocation_share_pct": 35.0,
            },
            {
                "iso3": "TCD",
                "intervention_category": CATEGORY_LEARNING,
                "allocated_quantity": 35,
                "allocation_share_pct": 35.0,
            },
        ]
        impact_a = estimate_country_projected_impact(
            base_tcd, records, target_scenario_id="SCEN-AAA"
        )
        self.assertEqual(impact_a["scenario_id"], "SCEN-AAA")
        self.assertAlmostEqual(impact_a["learning_allocation_share_pct"], 25.0)

        # If target_scenario_id has only missing-ID records, no allocation is matched
        impact_none = estimate_country_projected_impact(
            base_tcd,
            [{"iso3": "TCD", "intervention_category": CATEGORY_LEARNING, "allocated_quantity": 50, "allocation_share_pct": 50.0}],
            target_scenario_id="SCEN-AAA",
        )
        self.assertFalse(impact_none["has_any_allocation"])
        self.assertEqual(impact_none["status_message"], NO_ALLOCATION_MESSAGE)

    def test_06_low_medium_high_labelled_illustrative_projected_scenarios(self) -> None:
        base = get_country_baseline_indicators("TCD", self.evi_df)
        impact = estimate_country_projected_impact(
            base,
            [
                {
                    "iso3": "TCD",
                    "scenario_id": "SCEN-001",
                    "intervention_category": CATEGORY_LEARNING,
                    "allocated_quantity": 40,
                    "allocation_share_pct": 40.0,
                },
                {
                    "iso3": "TCD",
                    "scenario_id": "SCEN-001",
                    "intervention_category": CATEGORY_GENDER,
                    "allocated_quantity": 40,
                    "allocation_share_pct": 40.0,
                },
            ],
        )
        pdf = impact["projections_df"]
        self.assertEqual(list(pdf["Scenario Tier"]), ["Low", "Medium", "High"])
        self.assertTrue((pdf["Result Type"] == "Illustrative PROJECTED Scenario (Not Actual or Guaranteed)").all())
        self.assertTrue(all("Illustrative PROJECTED Planning Scenario" in s for s in pdf["Scenario"]))
        self.assertEqual(impact["disclaimer"], PROJECTION_DISCLAIMER)

    def test_07_projections_respect_indicator_bounds(self) -> None:
        base = get_country_baseline_indicators("TCD", self.evi_df)
        impact = estimate_country_projected_impact(
            base,
            [
                {
                    "iso3": "TCD",
                    "scenario_id": "SCEN-001",
                    "intervention_category": CATEGORY_LEARNING,
                    "allocated_quantity": 100,
                    "allocation_share_pct": 100.0,
                },
                {
                    "iso3": "TCD",
                    "scenario_id": "SCEN-001",
                    "intervention_category": CATEGORY_GENDER,
                    "allocated_quantity": 100,
                    "allocation_share_pct": 100.0,
                },
            ],
        )
        pdf = impact["projections_df"]
        self.assertTrue((pdf["PROJECTED LAYS (yrs)"] <= base["sample_lays_max"]).all())
        self.assertTrue((pdf["PROJECTED Gender Ineq (0–100)"] >= 0.0).all())

    def test_08_baseline_vs_projected_chart_renders_with_projected_labels(self) -> None:
        base = get_country_baseline_indicators("TCD", self.evi_df)
        impact = estimate_country_projected_impact(
            base,
            [
                {
                    "iso3": "TCD",
                    "scenario_id": "SCEN-001",
                    "intervention_category": CATEGORY_LEARNING,
                    "allocated_quantity": 25,
                    "allocation_share_pct": 25.0,
                }
            ],
        )
        fig = build_baseline_vs_projected_chart(base, impact)
        trace_names = [tr.name for tr in fig.data]
        self.assertIn("Baseline (Observed)", trace_names)
        self.assertIn("Illustrative PROJECTED (Low)", trace_names)
        self.assertIn("Illustrative PROJECTED (Medium)", trace_names)
        self.assertIn("Illustrative PROJECTED (High)", trace_names)

    def test_09_monitoring_streams_keep_proposed_confirmed_actual_separated(self) -> None:
        empty_streams = load_monitoring_streams(self.temp_dir)
        self.assertTrue(empty_streams["proposed_df"].empty)
        self.assertTrue(empty_streams["confirmed_df"].empty)
        self.assertTrue(empty_streams["actual_outcomes_df"].empty)

        pending = create_contribution_record(
            contributor_name="Monitor Test Donor",
            resource_type="Foundational Learning Programme Grant",
            quantity=1000.0,
            availability_date="2026-11-30",
            provenance_source="MoU #10",
            record_status=CONTRIBUTION_STATUS_PENDING,
            verification_evidence="MoU_10.pdf",
        )
        append_contribution_to_registry(self.temp_dir, pending)
        verified = authorize_contribution_verification(
            project_root=self.temp_dir,
            contribution_id=pending["contribution_id"],
            authorized_by="Finance Lead",
            verification_notes="Verified.",
        )
        sel = match_and_select_top_n_opportunities(verified, self.ranked_by_cat, top_n=2)
        opt = optimize_resource_allocation(verified, sel["selected_df"])
        save_scenario_run(self.temp_dir, opt, sel)

        streams_after = load_monitoring_streams(self.temp_dir)
        self.assertEqual(len(streams_after["proposed_df"]), 2)
        self.assertTrue(streams_after["confirmed_df"].empty)
        self.assertTrue(streams_after["actual_outcomes_df"].empty)

    def test_10_actual_outcomes_require_confirmed_deployment(self) -> None:
        with self.assertRaises(ValueError):
            record_actual_reported_outcome(
                project_root=self.temp_dir,
                confirmed_deployment_id="ALLOC-UNCONFIRMED",
                iso3="TCD",
                country="Chad",
                indicator_measured="Learning-Adjusted Years of Schooling (LAYS)",
                baseline_value=2.8,
                reported_actual_value=3.1,
                observation_date="2026-11-30",
                verification_source="National EMIS",
                reported_by="M&E Officer",
            )

    def test_11_actual_outcomes_reject_mismatched_iso3_or_country(self) -> None:
        """record_actual_reported_outcome must reject iso3 or country mismatches against the confirmed deployment."""
        dep = self._create_confirmed_deployment("11")
        with self.assertRaises(ValueError):
            record_actual_reported_outcome(
                project_root=self.temp_dir,
                confirmed_deployment_id=dep["allocation_id"],
                iso3="ZZZ",
                country=dep["country"],
                indicator_measured="Learning-Adjusted Years of Schooling (LAYS)",
                baseline_value=2.8,
                reported_actual_value=3.0,
                observation_date="2026-11-30",
                verification_source="National EMIS",
                reported_by="M&E Officer",
            )
        with self.assertRaises(ValueError):
            record_actual_reported_outcome(
                project_root=self.temp_dir,
                confirmed_deployment_id=dep["allocation_id"],
                iso3=dep["iso3"],
                country="Wrong Country Name",
                indicator_measured="Learning-Adjusted Years of Schooling (LAYS)",
                baseline_value=2.8,
                reported_actual_value=3.0,
                observation_date="2026-11-30",
                verification_source="National EMIS",
                reported_by="M&E Officer",
            )

    def test_12_actual_outcomes_reject_non_finite_values_nan_and_inf(self) -> None:
        """baseline_value and reported_actual_value must be finite numbers (NaN and infinity rejected)."""
        dep = self._create_confirmed_deployment("12")
        for bad_val in (float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                record_actual_reported_outcome(
                    project_root=self.temp_dir,
                    confirmed_deployment_id=dep["allocation_id"],
                    iso3=dep["iso3"],
                    country=dep["country"],
                    indicator_measured="Learning-Adjusted Years of Schooling (LAYS)",
                    baseline_value=bad_val,
                    reported_actual_value=3.0,
                    observation_date="2026-11-30",
                    verification_source="National EMIS",
                    reported_by="M&E Officer",
                )
            with self.assertRaises(ValueError):
                record_actual_reported_outcome(
                    project_root=self.temp_dir,
                    confirmed_deployment_id=dep["allocation_id"],
                    iso3=dep["iso3"],
                    country=dep["country"],
                    indicator_measured="Learning-Adjusted Years of Schooling (LAYS)",
                    baseline_value=2.8,
                    reported_actual_value=bad_val,
                    observation_date="2026-11-30",
                    verification_source="National EMIS",
                    reported_by="M&E Officer",
                )

    def test_13_actual_outcomes_require_verification_source_and_reporter(self) -> None:
        dep = self._create_confirmed_deployment("13")
        with self.assertRaises(ValueError):
            record_actual_reported_outcome(
                project_root=self.temp_dir,
                confirmed_deployment_id=dep["allocation_id"],
                iso3=dep["iso3"],
                country=dep["country"],
                indicator_measured="Learning-Adjusted Years of Schooling (LAYS)",
                baseline_value=2.8,
                reported_actual_value=3.0,
                observation_date="2026-11-30",
                verification_source="",
                reported_by="M&E Officer",
            )

    def test_14_actual_reported_outcome_persists_to_reported_outcomes_csv(self) -> None:
        dep = self._create_confirmed_deployment("14")
        saved_out = record_actual_reported_outcome(
            project_root=self.temp_dir,
            confirmed_deployment_id=dep["allocation_id"],
            iso3=dep["iso3"],
            country=dep["country"],
            indicator_measured="Learning-Adjusted Years of Schooling (LAYS)",
            baseline_value=2.8,
            reported_actual_value=3.05,
            observation_date="2026-11-30",
            verification_source="Ministry Follow-Up Assessment 2026",
            reported_by="M&E Specialist",
        )
        self.assertEqual(saved_out["outcome_status"], "actual_reported_outcome")
        streams_after = load_monitoring_streams(self.temp_dir)
        self.assertEqual(len(streams_after["confirmed_df"]), 1)
        self.assertEqual(len(streams_after["actual_outcomes_df"]), 1)

    def test_15_deterministic_reproducibility(self) -> None:
        base = get_country_baseline_indicators("NER", self.evi_df)
        allocs = [
            {
                "iso3": "NER",
                "scenario_id": "SCEN-REPRO",
                "intervention_category": CATEGORY_LEARNING,
                "allocated_quantity": 30,
                "allocation_share_pct": 30.0,
            }
        ]
        r1 = estimate_country_projected_impact(base, allocs)
        r2 = estimate_country_projected_impact(base, allocs)
        pd.testing.assert_frame_equal(r1["projections_df"], r2["projections_df"])

    def test_16_streamlit_phase10_page_shows_no_allocation_message_when_none_exists(self) -> None:
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Installed Streamlit version does not include streamlit.testing.v1.AppTest")

        empty_streams = {
            "proposed_df": pd.DataFrame(),
            "confirmed_df": pd.DataFrame(),
            "actual_outcomes_df": pd.DataFrame(),
        }
        with patch("src.impact_analysis.load_monitoring_streams", return_value=empty_streams):
            at = AppTest.from_file(
                str(self.root / "pages" / "4_Impact_Monitoring.py"),
                default_timeout=30,
            )
            at.run()
            self.assertFalse(at.exception, f"Phase 10 AppTest raised exception: {at.exception}")
            info_texts = [el.value for el in at.info]
            self.assertTrue(any(NO_ALLOCATION_MESSAGE in txt for txt in info_texts))


if __name__ == "__main__":
    unittest.main(verbosity=2)