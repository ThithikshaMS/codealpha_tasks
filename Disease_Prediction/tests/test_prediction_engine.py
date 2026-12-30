"""Controlled test suite for the Disease Prediction System inference & dashboard.

IMPORTANT:
    All inputs in this module are strictly controlled TEST FIXTURES read from
    existing benchmark datasets or synthetic edge cases solely for automated
    software verification. They are NEVER imported by ``app.py`` or presented
    as real patient assessments.

Run with:
    .\\venv\\Scripts\\python.exe -m unittest tests/test_prediction_engine.py -v
"""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app_components.charts import (  # noqa: E402
    build_combined_comparison_chart,
    build_completion_progress_chart,
    build_disease_donut_chart,
    build_disease_threshold_bullet_chart,
    build_home_model_performance_chart,
    build_positive_negative_stacked_chart,
    build_threshold_margin_chart,
)
from app_components.inference import (  # noqa: E402
    DiseasePredictionResult,
    compute_probability_extremes,
    run_single_prediction,
    run_unified_assessment,
)
from app_components.model_loader import LoadedModel, load_selected_models  # noqa: E402
from app_components.preprocessing_bridge import (  # noqa: E402
    validate_and_build_dataframe,
    verify_schemas_against_src,
)


def _load_controlled_fixtures():
    """Load read-only benchmark rows strictly for controlled parity testing."""
    src_dir = str(ROOT_DIR / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import preprocessing as src_pre

    Xh, yh, _ = src_pre.prepare_heart_data()
    Xd, yd, _ = src_pre.prepare_diabetes_data()
    Xb, yb, _ = src_pre.prepare_breast_cancer_data()
    return (Xh, yh), (Xd, yd), (Xb, yb)


class _BrokenPipeline:
    """Test double that simulates a runtime inference exception."""

    classes_ = np.array([0, 1])

    def predict_proba(self, _df):
        raise RuntimeError("Simulated inference failure")


class TestPredictionEngineAndCharts(unittest.TestCase):
    """Verify prediction workflow, thresholds, safeguards, and chart bindings."""

    @classmethod
    def setUpClass(cls):
        cls.models = load_selected_models()
        (cls.Xh, cls.yh), (cls.Xd, cls.yd), (cls.Xb, cls.yb) = _load_controlled_fixtures()

    def test_selected_models_and_baseline_exclusion(self):
        self.assertEqual(set(self.models.keys()), {"heart_disease", "diabetes", "breast_cancer"})
        self.assertEqual(self.models["heart_disease"].model_path.name, "heart_disease_model.joblib")
        self.assertEqual(self.models["diabetes"].model_path.name, "diabetes_improved_model.joblib")
        self.assertEqual(self.models["breast_cancer"].model_path.name, "breast_cancer_model.joblib")
        self.assertAlmostEqual(self.models["heart_disease"].threshold, 0.50, places=6)
        self.assertAlmostEqual(self.models["diabetes"].threshold, 0.30, places=6)
        self.assertAlmostEqual(self.models["breast_cancer"].threshold, 0.50, places=6)

    def test_schemas_match_src_preprocessing(self):
        report = verify_schemas_against_src()
        for disease_key, info in report.items():
            self.assertTrue(info["matches"], f"Schema mismatch for {disease_key}")

    def test_full_unified_assessment_and_threshold_parity(self):
        # Controlled test fixture: row 0 from Heart, Breast Cancer, and a complete non-NaN Diabetes row
        h_idx = 0
        b_idx = 0
        d_idx = int(self.Xd.dropna().index[0])

        h_row = self.Xh.iloc[h_idx].to_dict()
        d_row = self.Xd.loc[d_idx].to_dict()
        b_row = self.Xb.iloc[b_idx].to_dict()

        # Run unified assessment with exact Heart age/sex shared
        patient_info = {
            "patient_ref": "TEST_FIXTURE_CASE_A",
            "age": int(h_row["age"]),
            "sex": "Male" if h_row["sex"] == 1.0 else "Female",
        }
        result = run_unified_assessment(
            models=self.models,
            patient_info=patient_info,
            inputs_by_disease={
                "heart_disease": h_row,
                "diabetes": d_row,
                "breast_cancer": b_row,
            },
        )

        # Verify all 3 executed independently with exact feature lists
        for key, expected_df in [
            ("heart_disease", self.Xh),
            ("diabetes", self.Xd),
            ("breast_cancer", self.Xb),
        ]:
            res = result.disease_results[key]
            self.assertTrue(res.success, f"{key} failed: {res.errors}")
            self.assertEqual(res.feature_names, expected_df.columns.tolist())
            self.assertEqual(res.input_dataframe.columns.tolist(), expected_df.columns.tolist())
            self.assertGreaterEqual(res.positive_probability, 0.0)
            self.assertLessEqual(res.positive_probability, 1.0)
            self.assertGreaterEqual(res.negative_probability, 0.0)
            self.assertLessEqual(res.negative_probability, 1.0)
            self.assertAlmostEqual(res.positive_probability + res.negative_probability, 1.0, places=9)
            expected_class = int(res.positive_probability >= res.threshold)
            self.assertEqual(res.predicted_class, expected_class)

        # Verify exact probability parity for Heart & Breast Cancer
        p_h_direct = float(self.models["heart_disease"].pipeline.predict_proba(self.Xh.iloc[[h_idx]])[0, 1])
        p_b_direct = float(self.models["breast_cancer"].pipeline.predict_proba(self.Xb.iloc[[b_idx]])[0, 1])
        self.assertTrue(math.isclose(result.disease_results["heart_disease"].positive_probability, p_h_direct, abs_tol=1e-12))
        self.assertTrue(math.isclose(result.disease_results["breast_cancer"].positive_probability, p_b_direct, abs_tol=1e-12))

        # Verify dynamic highest / lowest calculation matches actual probabilities
        probs = {k: r.positive_probability for k, r in result.disease_results.items()}
        self.assertAlmostEqual(result.extremes.highest_value, max(probs.values()), places=12)
        self.assertAlmostEqual(result.extremes.lowest_value, min(probs.values()), places=12)
        self.assertIn(max(probs, key=probs.get), result.extremes.highest_keys)
        self.assertIn(min(probs, key=probs.get), result.extremes.lowest_keys)

        # Verify Diabetes & Breast Cancer explanations include required details
        self.assertIn("0.30", result.disease_results["diabetes"].explanation)
        self.assertIn("30%", result.disease_results["diabetes"].explanation)
        self.assertIn("M = 1", result.disease_results["breast_cancer"].explanation)
        self.assertIn("B = 0", result.disease_results["breast_cancer"].explanation)

        # Verify ALL interactive Altair charts build cleanly and reflect actual probabilities
        combined_spec = build_combined_comparison_chart(result).to_dict()
        combined_str = str(combined_spec)
        for key in ("heart_disease", "diabetes", "breast_cancer"):
            res = result.disease_results[key]
            donut_spec = build_disease_donut_chart(res).to_dict()
            bullet_spec = build_disease_threshold_bullet_chart(res).to_dict()
            self.assertIn(f"{res.positive_probability * 100:.1f}%", str(donut_spec))
            self.assertIn(f"Thr: {res.threshold_pct:.0f}%", str(bullet_spec))
            self.assertIn(res.display_name, combined_str)

        self.assertIsNotNone(build_positive_negative_stacked_chart(result))
        self.assertIsNotNone(build_threshold_margin_chart(result))
        self.assertIsNotNone(build_home_model_performance_chart())
        self.assertIsNotNone(
            build_completion_progress_chart([("Heart Disease", 13, 13), ("Diabetes", 8, 8), ("Breast Cancer", 30, 30)])
        )

    def test_diabetes_threshold_030_between_030_and_050(self):
        """Find a controlled benchmark Diabetes row where 0.30 <= p < 0.50 and verify class == 1."""
        probs = self.models["diabetes"].pipeline.predict_proba(self.Xd)[:, 1]
        matches = np.where((probs >= 0.30) & (probs < 0.50))[0]
        self.assertGreater(len(matches), 0, "Expected at least one Diabetes row with 0.30 <= p < 0.50")

        idx = int(matches[0])
        d_row = self.Xd.iloc[idx].to_dict()
        d_form = {k: (None if pd.isna(v) else v) for k, v in d_row.items()}

        res = run_single_prediction(
            loaded_model=self.models["diabetes"],
            patient_info={"age": int(d_row["Age"]), "sex": None},
            disease_inputs=d_form,
            allow_imputation=True,
        )
        self.assertTrue(res.success, res.errors)
        self.assertGreaterEqual(res.positive_probability, 0.30)
        self.assertLess(res.positive_probability, 0.50)
        self.assertEqual(res.predicted_class, 1)
        self.assertAlmostEqual(res.threshold, 0.30, places=6)
        self.assertGreater(res.threshold_margin_pct, 0.0)

    def test_diabetes_zero_handling_and_pregnancies_zero(self):
        df_d, val_d = validate_and_build_dataframe(
            "diabetes",
            {"age": 35, "sex": None},
            {
                "Pregnancies": 0,
                "Glucose": 0,
                "BloodPressure": 70,
                "SkinThickness": 0,
                "Insulin": 0,
                "BMI": 0,
                "DiabetesPedigreeFunction": 0.45,
            },
            allow_imputation=False,
        )
        self.assertTrue(val_d.is_valid, val_d.errors)
        self.assertEqual(int(df_d.loc[0, "Pregnancies"]), 0)
        for col in ("Glucose", "SkinThickness", "Insulin", "BMI"):
            self.assertTrue(pd.isna(df_d.loc[0, col]))
        self.assertEqual(len(val_d.warnings), 4)

    def test_missing_and_invalid_inputs_are_rejected(self):
        # Empty submission must fail for all 3 models
        res = run_unified_assessment(self.models, {"age": None, "sex": None}, {})
        for r in res.disease_results.values():
            self.assertFalse(r.success)
            self.assertGreater(len(r.errors), 0)
        self.assertIsNone(res.extremes.highest_value)
        self.assertIsNone(res.extremes.lowest_value)

        # Invalid category for Heart Disease must fail
        bad_heart = self.Xh.iloc[0].to_dict()
        bad_heart["cp"] = 99.0
        h_res = run_single_prediction(
            self.models["heart_disease"],
            {"age": int(bad_heart["age"]), "sex": "Male"},
            bad_heart,
        )
        self.assertFalse(h_res.success)
        self.assertTrue(any("invalid category" in e.lower() for e in h_res.errors))

        # Out-of-range age must fail
        bad_age_df, bad_age_val = validate_and_build_dataframe(
            "diabetes",
            {"age": 150, "sex": None},
            self.Xd.dropna().iloc[0].to_dict(),
        )
        self.assertIsNone(bad_age_df)
        self.assertFalse(bad_age_val.is_valid)

    def test_graceful_inference_error_handling(self):
        broken_model = LoadedModel(
            disease_key="diabetes",
            display_name="Diabetes",
            model_path=Path("models/diabetes_improved_model.joblib"),
            pipeline=_BrokenPipeline(),
            threshold=0.30,
            model_name="Broken Test Double",
            classifier_class="_BrokenPipeline",
            feature_names=self.models["diabetes"].feature_names,
            pipeline_steps=(),
            artifact_format="dict",
        )
        d_row = self.Xd.dropna().iloc[0].to_dict()
        res = run_single_prediction(broken_model, {"age": int(d_row["Age"])}, d_row)
        self.assertFalse(res.success)
        self.assertTrue(any("RuntimeError" in e for e in res.errors))

    def test_tie_handling_in_extremes(self):
        r1 = DiseasePredictionResult("heart_disease", "Heart Disease", "LR", "LR", 0.5, 0.6, 0.6, 0.4, 1, success=True)
        r2 = DiseasePredictionResult("diabetes", "Diabetes", "SVM", "SVC", 0.3, 0.6, 0.6, 0.4, 1, success=True)
        r3 = DiseasePredictionResult("breast_cancer", "Breast Cancer", "LR", "LR", 0.5, 0.2, 0.2, 0.8, 0, success=True)
        ext = compute_probability_extremes({"heart_disease": r1, "diabetes": r2, "breast_cancer": r3})
        self.assertEqual(set(ext.highest_keys), {"heart_disease", "diabetes"})
        self.assertEqual(ext.lowest_keys, ["breast_cancer"])

    def test_streamlit_apptest_all_pages_and_dashboard(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Home exception: {at.exception}")

        # Verify clean top navigation labels (Home, Patient Info, Assessment, Results)
        top_labels = [
            b.label for b in at.button
            if b.key and b.key.startswith("topnav_")
        ]
        self.assertEqual(top_labels, ["Home", "Patient Info", "Assessment", "Results"])

        # Verify hamburger menu button is removed and heading anchors are hidden via CSS
        self.assertEqual([b for b in at.button if b.key == "drawer_toggle_btn"], [])
        from app_components.theme import GLOBAL_CSS
        self.assertIn("stHeaderActionElements", GLOBAL_CSS)

        # Verify Home page does NOT display technical ML jargon
        home_text = " ".join(m.value for m in at.markdown)
        for forbidden in ("Logistic Regression", "SVM Balanced", "ROC-AUC", "F1 Score", "Cross-Validation", "Model Benchmark Performance"):
            self.assertNotIn(forbidden, home_text, f"Unexpected technical text on Home: {forbidden}")

        # Verify navigation via both top bar and sidebar drawer
        for page_name in ("Patient Information", "Disease Assessment", "Results Dashboard"):
            nav_btn = [b for b in at.button if b.key == f"topnav_{page_name}"][0]
            nav_btn.click().run()
            self.assertFalse(at.exception, f"{page_name} exception: {at.exception}")

        side_home = [b for b in at.button if b.key == "sidenav_Home / Introduction"][0]
        side_home.click().run()
        self.assertFalse(at.exception, f"Sidebar Home navigation exception: {at.exception}")
        self.assertEqual(at.session_state["active_page"], "Home / Introduction")
        self.assertFalse(at.session_state["drawer_open"])

        # Populate controlled test result into session state and verify full graph dashboard renders
        h_row = self.Xh.iloc[0].to_dict()
        d_row = self.Xd.dropna().iloc[0].to_dict()
        b_row = self.Xb.iloc[0].to_dict()
        pi = {"patient_ref": "TEST_FIXTURE_UI", "age": int(h_row["age"]), "sex": "Male" if h_row["sex"] == 1.0 else "Female"}
        at.session_state["latest_result"] = run_unified_assessment(
            self.models,
            pi,
            {"heart_disease": h_row, "diabetes": d_row, "breast_cancer": b_row},
        )
        at.session_state["active_page"] = "Results Dashboard"
        at.run()
        self.assertFalse(at.exception, f"Populated Results Dashboard exception: {at.exception}")


if __name__ == "__main__":
    unittest.main()
