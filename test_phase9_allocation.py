"""
EduRescue - Phase 9 Resource Contribution, Ranking, Optimisation & Interactive Map Test Suite (22 Tests)
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.country_analysis import load_country_analysis_data
from src.optimizer import (
    ALLOCATION_STATUS_CONFIRMED,
    ALLOCATION_STATUS_PROPOSED,
    DISTRIBUTION_EQUAL,
    DISTRIBUTION_SIGNAL_PROP,
    build_allocation_coverage_choropleth,
    build_resource_allocation_choropleth,
    confirm_allocation_deployment,
    detect_available_pulp_solver,
    optimize_resource_allocation,
    save_scenario_run,
    validate_allocation_constraints,
)
from src.resource_mapping import (
    CATEGORY_GENDER,
    CATEGORY_LEARNING,
    CONTRIBUTION_STATUS_HYPOTHETICAL,
    CONTRIBUTION_STATUS_PENDING,
    CONTRIBUTION_STATUS_VERIFIED,
    RESOURCE_CATALOGUE,
    VALID_INTERVENTION_CATEGORIES,
    append_contribution_to_registry,
    authorize_contribution_verification,
    build_country_allocation_map_frame,
    collect_and_rank_opportunities_by_category,
    create_contribution_record,
    get_country_allocation_details,
    load_contribution_registry,
    match_and_select_top_n_opportunities,
)


class TestPhase9Allocation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parent
        cls.data = load_country_analysis_data(cls.root)
        cls.evi_df = cls.data["evi"]
        cls.opp_bundle = collect_and_rank_opportunities_by_category(cls.data)
        cls.ranked_by_cat = cls.opp_bundle["ranked_by_category"]
        with (cls.root / "data" / "raw" / "custom_geo.json").open("r", encoding="utf-8") as f:
            cls.geojson = json.load(f)

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="edurescue_p9_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_01_actual_phase8_categories_mapped_correctly(self) -> None:
        for _, spec in RESOURCE_CATALOGUE.items():
            self.assertIn(spec["compatible_category"], VALID_INTERVENTION_CATEGORIES)
            self.assertIn(spec["unit"], {"kits", "guides", "vouchers", "USD"})

    def test_02_compatible_resource_types_accepted(self) -> None:
        rec = create_contribution_record(
            contributor_name="Test Partner",
            resource_type="Foundational Literacy & Numeracy Learning Kits",
            quantity=150,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        self.assertEqual(rec["compatible_category"], CATEGORY_LEARNING)
        self.assertEqual(rec["unit"], "kits")

    def test_03_incompatible_or_unknown_resource_types_rejected(self) -> None:
        with self.assertRaises(ValueError):
            create_contribution_record(
                contributor_name="Bad Donor",
                resource_type="Unapproved Classroom Tablets",
                quantity=50,
                availability_date="2026-11-30",
                provenance_source="Unit test",
            )
        with self.assertRaises(ValueError):
            create_contribution_record(
                contributor_name="Fractional Kit Donor",
                resource_type="Foundational Literacy & Numeracy Learning Kits",
                quantity=10.5,
                availability_date="2026-11-30",
                provenance_source="Unit test",
            )

    def test_04_ineligible_phase8_statuses_excluded(self) -> None:
        for cat_df in self.ranked_by_cat.values():
            if not cat_df.empty:
                isos = set(cat_df["iso3"].tolist())
                self.assertNotIn("ESH", isos)
                self.assertNotIn("MYT", isos)

        filtered_bundle = collect_and_rank_opportunities_by_category(
            self.data, filtered_out_isos=["TCD"]
        )
        for cat_df in filtered_bundle["ranked_by_category"].values():
            if not cat_df.empty:
                self.assertNotIn("TCD", set(cat_df["iso3"].tolist()))

    def test_05_contextual_and_conditional_options_never_eligible(self) -> None:
        for cat_name, cat_df in self.ranked_by_cat.items():
            self.assertIn(cat_name, VALID_INTERVENTION_CATEGORIES)
            if not cat_df.empty:
                self.assertTrue(cat_df["evidence_signal_score"].notna().all())

    def test_06_learning_and_gender_ranked_separately(self) -> None:
        self.assertEqual(set(self.ranked_by_cat.keys()), {CATEGORY_LEARNING, CATEGORY_GENDER})
        learn_df = self.ranked_by_cat[CATEGORY_LEARNING]
        gender_df = self.ranked_by_cat[CATEGORY_GENDER]
        if not learn_df.empty:
            self.assertTrue((learn_df["intervention_category"] == CATEGORY_LEARNING).all())
        if not gender_df.empty:
            self.assertTrue((gender_df["intervention_category"] == CATEGORY_GENDER).all())

    def test_07_top_5_selection(self) -> None:
        contrib = create_contribution_record(
            contributor_name="Top5 Donor",
            resource_type="Foundational Literacy & Numeracy Learning Kits",
            quantity=100,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        sel = match_and_select_top_n_opportunities(contrib, self.ranked_by_cat, top_n=5)
        self.assertLessEqual(sel["selected_count"], 5)
        self.assertGreater(sel["selected_count"], 0)

    def test_08_top_10_selection(self) -> None:
        contrib = create_contribution_record(
            contributor_name="Top10 Donor",
            resource_type="Targeted Student Retention Stipend Vouchers",
            quantity=200,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        sel = match_and_select_top_n_opportunities(contrib, self.ranked_by_cat, top_n=10)
        self.assertLessEqual(sel["selected_count"], 10)
        self.assertGreater(sel["selected_count"], 0)

    def test_09_custom_top_n_selection(self) -> None:
        contrib = create_contribution_record(
            contributor_name="CustomN Donor",
            resource_type="Foundational Learning Programme Grant",
            quantity=30000.0,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        sel = match_and_select_top_n_opportunities(contrib, self.ranked_by_cat, top_n=3)
        self.assertEqual(sel["selected_count"], 3)

    def test_10_fewer_eligible_than_requested_not_fabricated(self) -> None:
        contrib = create_contribution_record(
            contributor_name="Scoped Donor",
            resource_type="Foundational Literacy & Numeracy Learning Kits",
            quantity=50,
            availability_date="2026-11-30",
            provenance_source="Unit test",
            geographic_scope="iso3_list",
            allowed_values=["TCD", "ESH"],
        )
        sel = match_and_select_top_n_opportunities(contrib, self.ranked_by_cat, top_n=10)
        self.assertEqual(sel["selected_count"], 1)
        self.assertEqual(sel["selected_df"].iloc[0]["iso3"], "TCD")

    def test_11_equal_evidence_signals_disclosed_as_ties(self) -> None:
        mod_data = {k: v.copy() for k, v in self.data.items()}
        tcd_row = mod_data["evi"][mod_data["evi"]["iso3"] == "TCD"].iloc[0]
        mod_data["evi"].loc[mod_data["evi"]["iso3"] == "NER", "lays"] = tcd_row["lays"]
        mod_data["evi"].loc[mod_data["evi"]["iso3"] == "NER", "learning_vulnerability"] = tcd_row["learning_vulnerability"]

        res = collect_and_rank_opportunities_by_category(mod_data)
        learn_df = res["ranked_by_category"][CATEGORY_LEARNING]
        tcd_rk = int(learn_df[learn_df["iso3"] == "TCD"].iloc[0]["category_rank"])
        ner_rk = int(learn_df[learn_df["iso3"] == "NER"].iloc[0]["category_rank"])
        self.assertEqual(tcd_rk, ner_rk)
        self.assertTrue(bool(learn_df[learn_df["iso3"] == "TCD"].iloc[0]["is_tied_rank"]))

    def test_12_evi_displayed_as_context_not_tie_breaker(self) -> None:
        mod_data = {k: v.copy() for k, v in self.data.items()}
        tcd_row = mod_data["evi"][mod_data["evi"]["iso3"] == "TCD"].iloc[0]
        mod_data["evi"].loc[mod_data["evi"]["iso3"] == "AGO", "lays"] = tcd_row["lays"]
        mod_data["evi"].loc[mod_data["evi"]["iso3"] == "AGO", "learning_vulnerability"] = tcd_row["learning_vulnerability"]
        mod_data["evi"].loc[mod_data["evi"]["iso3"] == "TCD", "evi_primary_score"] = 99.9

        res = collect_and_rank_opportunities_by_category(mod_data)
        learn_df = res["ranked_by_category"][CATEGORY_LEARNING]
        ago_idx = learn_df.index[learn_df["iso3"] == "AGO"].tolist()[0]
        tcd_idx = learn_df.index[learn_df["iso3"] == "TCD"].tolist()[0]
        self.assertLess(ago_idx, tcd_idx)
        self.assertIn("evi_primary_score_context", learn_df.columns)

    def test_13_allocation_share_pct_from_original_user_entered_quantity(self) -> None:
        """allocation_share_pct = allocated_quantity / original_user_entered_resource_quantity * 100."""
        contrib = create_contribution_record(
            contributor_name="Pct Share Donor",
            resource_type="Foundational Learning Programme Grant",
            quantity=1000.0,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        sel = match_and_select_top_n_opportunities(contrib, self.ranked_by_cat, top_n=4)
        oids = sel["selected_df"]["opportunity_id"].tolist()
        limits = {oids[0]: 300.0, oids[1]: 200.0, oids[2]: 100.0, oids[3]: 0.0}
        opt = optimize_resource_allocation(contrib, sel["selected_df"], planning_limits=limits)
        adf = opt["allocations_df"]
        self.assertAlmostEqual(float(adf.iloc[0]["allocation_share_pct"]), 30.0)
        self.assertAlmostEqual(float(adf.iloc[1]["allocation_share_pct"]), 20.0)
        self.assertAlmostEqual(float(adf.iloc[2]["allocation_share_pct"]), 10.0)
        self.assertAlmostEqual(float(adf.iloc[3]["allocation_share_pct"]), 0.0)
        self.assertAlmostEqual(opt["pct_allocated"], 60.0)
        self.assertAlmostEqual(opt["pct_unallocated"], 40.0)

    def test_14_signal_proportional_distribution(self) -> None:
        contrib = create_contribution_record(
            contributor_name="Prop Grant",
            resource_type="Foundational Learning Programme Grant",
            quantity=1000.0,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        sel = match_and_select_top_n_opportunities(contrib, self.ranked_by_cat, top_n=5)
        opt = optimize_resource_allocation(contrib, sel["selected_df"], distribution_rule=DISTRIBUTION_SIGNAL_PROP)
        adf = opt["allocations_df"]
        self.assertGreaterEqual(float(adf.iloc[0]["allocated_quantity"]), float(adf.iloc[-1]["allocated_quantity"]))

    def test_15_integer_vs_continuous_usd_and_two_stage_maximisation(self) -> None:
        kit_contrib = create_contribution_record(
            contributor_name="Kit Pool",
            resource_type="Foundational Literacy & Numeracy Learning Kits",
            quantity=103,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        sel_k = match_and_select_top_n_opportunities(kit_contrib, self.ranked_by_cat, top_n=5)
        opt_k = optimize_resource_allocation(kit_contrib, sel_k["selected_df"], distribution_rule=DISTRIBUTION_EQUAL)
        self.assertEqual(opt_k["total_allocated"], 103)
        self.assertEqual(opt_k["unallocated_surplus"], 0)
        for qty in opt_k["allocations_df"]["allocated_quantity"]:
            self.assertEqual(int(qty), qty)

        usd_contrib = create_contribution_record(
            contributor_name="USD Pool",
            resource_type="Foundational Learning Programme Grant",
            quantity=103.5,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        sel_u = match_and_select_top_n_opportunities(usd_contrib, self.ranked_by_cat, top_n=3)
        opt_u = optimize_resource_allocation(usd_contrib, sel_u["selected_df"], distribution_rule=DISTRIBUTION_EQUAL)
        self.assertAlmostEqual(opt_u["total_allocated"], 103.5)
        self.assertAlmostEqual(float(opt_u["allocations_df"].iloc[0]["allocated_quantity"]), 34.5)

    def test_16_optional_country_cap_and_infeasible_reporting(self) -> None:
        contrib = create_contribution_record(
            contributor_name="Cap Test",
            resource_type="Foundational Literacy & Numeracy Learning Kits",
            quantity=100,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        sel = match_and_select_top_n_opportunities(contrib, self.ranked_by_cat, top_n=5)
        opt_cap = optimize_resource_allocation(contrib, sel["selected_df"], max_country_units=12.0)
        by_iso = opt_cap["allocations_df"].groupby("iso3")["allocated_quantity"].sum()
        self.assertTrue((by_iso <= 12.0).all())
        self.assertEqual(opt_cap["total_allocated"] + opt_cap["unallocated_surplus"], 100)

        opt_inf = optimize_resource_allocation(contrib, sel["selected_df"], min_opportunity_units=30.0)
        self.assertFalse(opt_inf["is_feasible"])
        self.assertEqual(opt_inf["solver_status"], "Infeasible")
        self.assertTrue(opt_inf["allocations_df"].empty)

    def test_17_solver_detection_and_post_solve_validator(self) -> None:
        solver = detect_available_pulp_solver()
        self.assertIsNotNone(solver)
        with patch("pulp.listSolvers", return_value=[]):
            with self.assertRaises(RuntimeError):
                detect_available_pulp_solver()

        bad_df = pd.DataFrame([{"opportunity_id": "TCD__1", "iso3": "TCD", "allocated_quantity": 9.5}])
        val = validate_allocation_constraints(bad_df, supply_quantity=5.0, unallocated_surplus=0.0, divisible=False)
        self.assertFalse(val["is_valid"])

    def test_18_verified_contribution_still_produces_proposed_allocation_until_confirmed(self) -> None:
        """Verified contributions NEVER auto-label allocations as confirmed_deployed."""
        pending = create_contribution_record(
            contributor_name="Donor Org",
            resource_type="Foundational Learning Programme Grant",
            quantity=2000.0,
            availability_date="2026-11-30",
            provenance_source="MoU #2",
            record_status=CONTRIBUTION_STATUS_PENDING,
            verification_evidence="MoU_2.pdf",
        )
        append_contribution_to_registry(self.temp_dir, pending)
        verified = authorize_contribution_verification(
            project_root=self.temp_dir,
            contribution_id=pending["contribution_id"],
            authorized_by="Finance Lead",
            verification_notes="Verified.",
        )
        self.assertEqual(verified["record_status"], CONTRIBUTION_STATUS_VERIFIED)
        self.assertEqual(len(load_contribution_registry(self.temp_dir, latest_only=False)), 2)

        sel = match_and_select_top_n_opportunities(verified, self.ranked_by_cat, top_n=2)
        opt = optimize_resource_allocation(verified, sel["selected_df"])
        map_df = build_country_allocation_map_frame(self.evi_df, self.opp_bundle, sel, opt)

        rec0 = opt["allocations_df"].iloc[0].to_dict()
        self.assertEqual(rec0["allocation_status"], ALLOCATION_STATUS_PROPOSED)
        self.assertTrue((map_df["allocation_status"] == ALLOCATION_STATUS_PROPOSED).all())

        with self.assertRaises(ValueError):
            confirm_allocation_deployment(
                project_root=self.temp_dir,
                allocation_record=rec0,
                deployment_evidence="",
                confirmed_by="Country Director",
                deployment_date="2026-12-01",
            )

        dep = confirm_allocation_deployment(
            project_root=self.temp_dir,
            allocation_record=rec0,
            deployment_evidence="Receipt_001.pdf",
            confirmed_by="Country Director",
            deployment_date="2026-12-01",
        )
        self.assertEqual(dep["allocation_status"], ALLOCATION_STATUS_CONFIRMED)
        self.assertTrue((self.temp_dir / "data" / "allocations" / "confirmed_deployments.csv").exists())

    def test_19_allocation_map_54_geojson_iso3_join_and_percentages(self) -> None:
        contrib = create_contribution_record(
            contributor_name="Map Test",
            resource_type="Foundational Literacy & Numeracy Learning Kits",
            quantity=100,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        sel = match_and_select_top_n_opportunities(contrib, self.ranked_by_cat, top_n=5)
        opt = optimize_resource_allocation(contrib, sel["selected_df"])
        map_df = build_country_allocation_map_frame(
            evi_df=self.evi_df,
            opp_bundle=self.opp_bundle,
            selection_result=sel,
            optimization_result=opt,
            filtered_out_isos=["DZA"],
        )

        geo_isos = {feat["properties"]["iso_a3"] for feat in self.geojson["features"]}
        self.assertEqual(set(map_df["iso3"]), geo_isos)
        self.assertEqual(len(map_df), 54)

        funded = map_df[map_df["allocation_coverage_status"] == "Selected & Funded"]
        self.assertTrue(np.allclose(funded["allocation_share_pct"], 20.0))

        non_funded = map_df[map_df["allocation_coverage_status"] != "Selected & Funded"]
        self.assertTrue(non_funded["allocated_quantity_plot"].isna().all())
        self.assertTrue(non_funded["allocation_share_pct"].isna().all())

    def test_20_choropleths_and_country_click_details_include_percentage(self) -> None:
        contrib = create_contribution_record(
            contributor_name="Figure Test",
            resource_type="Foundational Literacy & Numeracy Learning Kits",
            quantity=100,
            availability_date="2026-11-30",
            provenance_source="Unit test",
        )
        sel = match_and_select_top_n_opportunities(contrib, self.ranked_by_cat, top_n=5)
        opt = optimize_resource_allocation(contrib, sel["selected_df"])
        map_df = build_country_allocation_map_frame(self.evi_df, self.opp_bundle, sel, opt)

        fig_v2 = build_resource_allocation_choropleth(map_df, self.geojson)
        fig_v3 = build_allocation_coverage_choropleth(map_df, self.geojson)
        self.assertEqual(fig_v2.layout.clickmode, "event+select")
        self.assertEqual(fig_v3.layout.clickmode, "event+select")
        v2_hover = " ".join(" ".join(tr.text) for tr in fig_v2.data)
        self.assertIn("Allocation Share", v2_hover)

        target_iso = sel["selected_df"].iloc[0]["iso3"]
        details = get_country_allocation_details(target_iso, self.evi_df, self.opp_bundle, sel, opt)
        self.assertAlmostEqual(float(details["allocation_share_pct"]), 20.0)
        self.assertAlmostEqual(float(details["records"][0]["allocation_share_pct"]), 20.0)

    def test_21_streamlit_phase9_page_renders(self) -> None:
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Installed Streamlit version does not include streamlit.testing.v1.AppTest")

        at_p9 = AppTest.from_file(
            str(self.root / "pages" / "3_Resource_Allocation.py"),
            default_timeout=30,
        )
        at_p9.run()
        self.assertFalse(at_p9.exception, f"Phase 9 page raised exception: {at_p9.exception}")

    def test_22_duplicate_and_zero_or_negative_deployment_confirmations_rejected(self) -> None:
        """Reject duplicate deployment confirmations and allocations with zero or negative quantities."""
        pending = create_contribution_record(
            contributor_name="Dup Check Donor",
            resource_type="Foundational Learning Programme Grant",
            quantity=1000.0,
            availability_date="2026-11-30",
            provenance_source="MoU #22",
            record_status=CONTRIBUTION_STATUS_PENDING,
            verification_evidence="MoU_22.pdf",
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
        rec0 = opt["allocations_df"].iloc[0].to_dict()

        confirmed_rec = confirm_allocation_deployment(
            project_root=self.temp_dir,
            allocation_record=rec0,
            deployment_evidence="Receipt_22A.pdf",
            confirmed_by="Country Director",
            deployment_date="2026-12-01",
        )

        with self.assertRaises(ValueError):
            confirm_allocation_deployment(
                project_root=self.temp_dir,
                allocation_record=confirmed_rec,
                deployment_evidence="Receipt_22B.pdf",
                confirmed_by="Country Director",
                deployment_date="2026-12-02",
            )

        with self.assertRaises(ValueError):
            confirm_allocation_deployment(
                project_root=self.temp_dir,
                allocation_record=rec0,
                deployment_evidence="Receipt_22C.pdf",
                confirmed_by="Country Director",
                deployment_date="2026-12-02",
            )

        for invalid_qty in (0.0, -50.0):
            bad_qty_rec = dict(rec0)
            bad_qty_rec["allocation_id"] = f"ALLOC-BAD-{int(abs(invalid_qty))}"
            bad_qty_rec["allocated_quantity"] = invalid_qty
            with self.assertRaises(ValueError):
                confirm_allocation_deployment(
                    project_root=self.temp_dir,
                    allocation_record=bad_qty_rec,
                    deployment_evidence="Receipt_Zero.pdf",
                    confirmed_by="Country Director",
                    deployment_date="2026-12-02",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)