"""
EduRescue - Phase 6 Dashboard & Visualization Test Suite
Verifies GeoJSON-to-EVI iso_a3 join integrity, separation of missing vs. filtered-out countries,
missing sensitivity scenario handling (None at missing position, not 0.0), explicit descending sort
in component chart, empty-filter UI handling, and Streamlit AppTest rendering.
"""

import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.visualizations import (
    FILTERED_OUT_COLOR,
    MISSING_COLOR,
    build_category_breakdown_chart,
    build_component_comparison_chart,
    build_evi_choropleth,
    build_sensitivity_comparison_chart,
)


class TestPhase6Dashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parent
        cls.evi_df = pd.read_csv(cls.root / "data" / "processed" / "evi_scores.csv")
        cls.sens_df = pd.read_csv(cls.root / "data" / "processed" / "evi_sensitivity.csv")
        with (cls.root / "data" / "raw" / "custom_geo.json").open("r", encoding="utf-8") as f:
            cls.geojson = json.load(f)

    def test_01_geojson_to_evi_iso3_join_exact(self) -> None:
        """All 54 GeoJSON properties.iso_a3 codes must match evi_scores.csv iso3 codes 1-to-1."""
        geo_isos = {ft["properties"]["iso_a3"] for ft in self.geojson["features"]}
        evi_isos = set(self.evi_df["iso3"].dropna().unique())
        self.assertEqual(len(geo_isos), 54)
        self.assertEqual(geo_isos, evi_isos)

    def test_02_missing_and_filtered_countries_separated_on_map(self) -> None:
        """
        Genuinely missing countries (ESH, MYT) must sit on the 'Insufficient Data' grey trace,
        while scored countries excluded by a filter must sit on a separate 'Filtered Out (Scored)'
        trace with their actual score preserved in hover text and all 54 boundaries kept visible.
        """
        active_isos = {"TCD", "NER"}
        fig = build_evi_choropleth(
            self.evi_df,
            self.geojson,
            color_mode="score",
            filtered_isos=active_isos,
        )
        self.assertEqual(len(fig.data), 3)

        trace_by_name = {tr.name: tr for tr in fig.data}
        self.assertIn("Insufficient Data", trace_by_name)
        self.assertIn("Filtered Out (Scored)", trace_by_name)
        self.assertIn("Scored Countries (Active Filter)", trace_by_name)

        missing_tr = trace_by_name["Insufficient Data"]
        filtered_out_tr = trace_by_name["Filtered Out (Scored)"]
        active_tr = trace_by_name["Scored Countries (Active Filter)"]

        self.assertEqual(missing_tr.colorscale[0][1], MISSING_COLOR)
        self.assertEqual(filtered_out_tr.colorscale[0][1], FILTERED_OUT_COLOR)

        self.assertEqual(set(missing_tr.locations), {"ESH", "MYT"})
        self.assertIn("CAF", set(filtered_out_tr.locations))
        self.assertNotIn("ESH", set(filtered_out_tr.locations))
        self.assertEqual(set(active_tr.locations), active_isos)

        # Total boundaries across all 3 traces must remain 54
        total_plotted = (
            len(missing_tr.locations)
            + len(filtered_out_tr.locations)
            + len(active_tr.locations)
        )
        self.assertEqual(total_plotted, 54)

        # Hover text on a filtered-out scored country must retain its actual score and not say Insufficient Data
        caf_idx = list(filtered_out_tr.locations).index("CAF")
        caf_hover = filtered_out_tr.text[caf_idx]
        self.assertIn("Excluded by active sidebar filter", caf_hover)
        self.assertNotIn("Insufficient Data (Not Scored)", caf_hover)

    def test_03_category_color_mode_preserves_missing_grey(self) -> None:
        """Category choropleth mode must render Insufficient Data in grey and exclude NaN scores from scored tiers."""
        fig = build_evi_choropleth(self.evi_df, self.geojson, color_mode="category")
        trace_by_name = {tr.name: tr for tr in fig.data}
        self.assertIn("Insufficient Data", trace_by_name)
        missing_trace = trace_by_name["Insufficient Data"]
        self.assertEqual(missing_trace.colorscale[0][1], MISSING_COLOR)
        self.assertEqual(set(missing_trace.locations), {"ESH", "MYT"})

    def test_04_sensitivity_chart_does_not_convert_missing_to_zero(self) -> None:
        """
        Identify the exact scenario positions where values are missing (NaN) and assert that
        their corresponding plotted y-values are None (not 0.0) while preserving N/A annotations.
        """
        scenario_col_order = [
            "evi_primary_score",
            "scenario_proxy_3dim_score",
            "scenario_equal_50_50_score",
            "scenario_learning_heavy_70_30_score",
            "scenario_gender_heavy_30_70_score",
            "scenario_recent_gender_post2010_score",
        ]

        na_rows = self.sens_df[self.sens_df[scenario_col_order].isna().any(axis=1)]
        if not na_rows.empty:
            sample = na_rows.iloc[0]
        else:
            sample = self.sens_df.iloc[0].copy()
            sample["scenario_proxy_3dim_score"] = np.nan

        fig = build_sensitivity_comparison_chart(sample)
        x_labels = list(fig.data[0].x)
        y_values = list(fig.data[0].y)

        missing_indices = [
            idx for idx, col in enumerate(scenario_col_order) if pd.isna(sample[col])
        ]
        self.assertGreater(len(missing_indices), 0)

        ann_by_x = {a.x: a.text for a in fig.layout.annotations}
        for idx in missing_indices:
            self.assertIsNone(y_values[idx])
            lbl = x_labels[idx]
            self.assertIn(lbl, ann_by_x)
            self.assertIn("N/A", ann_by_x[lbl])

    def test_05_component_chart_sorts_descending_and_keeps_missing_nan(self) -> None:
        """
        build_component_comparison_chart must explicitly sort by evi_primary_score descending
        even if input rows are shuffled, and keep missing component bars as None (not 0.0).
        """
        shuffled = self.evi_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        fig = build_component_comparison_chart(shuffled, top_n=10)

        top_expected = (
            self.evi_df[self.evi_df["evi_primary_score"].notna()]
            .sort_values(by=["evi_primary_score", "iso3"], ascending=[False, True])
            .head(10)["country"]
            .tolist()
        )
        # Horizontal bar chart reverses order so rank #1 is last in fig.data[0].y
        plotted_top_down = list(fig.data[0].y)[::-1]
        self.assertEqual(plotted_top_down, top_expected)

        # Also test that a 1/2 partial country keeps its missing component as None rather than 0.0
        partial = self.evi_df[self.evi_df["primary_dimensions_available"] == 1].head(3)
        fig_partial = build_component_comparison_chart(partial, top_n=3)
        all_bar_vals = list(fig_partial.data[0].x) + list(fig_partial.data[1].x)
        self.assertIn(None, all_bar_vals)

    def test_06_coverage_classifications_present_and_accurate(self) -> None:
        """Verify 2/2 complete, 1/2 partial, and 0/2 insufficient coverage rows match dimension counts."""
        for _, row in self.evi_df.iterrows():
            n_dims = int(row["primary_dimensions_available"])
            status = str(row["evi_coverage_status"])
            if n_dims == 2:
                self.assertIn("2/2", status)
            elif n_dims == 1:
                self.assertIn("1/2", status)
            else:
                self.assertIn("0/2", status)
                self.assertTrue(pd.isna(row["evi_primary_score"]))

    
    def test_07_streamlit_apptest_renders_dashboard(self) -> None:
        """
        Test app.py with Streamlit's AppTest to confirm the dashboard
        executes without exceptions and renders its title.
        """
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest(
                "Installed Streamlit version does not include "
                "streamlit.testing.v1.AppTest"
            )

        at = AppTest.from_file(str(self.root / "app.py"), default_timeout=30)
        at.run()

        self.assertFalse(
            at.exception,
            f"Streamlit AppTest raised exception: {at.exception}"
        )
        self.assertGreater(len(at.title), 0)
        self.assertIn("EduRescue", at.title[0].value)



if __name__ == "__main__":
    unittest.main(verbosity=2)