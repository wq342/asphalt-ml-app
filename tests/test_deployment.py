"""Checks for public deployment and explicitly enabled trusted model uploads."""

import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from sklearn.dummy import DummyRegressor
from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
UPLOAD_FLAG = "ASPHALT_ALLOW_MODEL_UPLOAD"


class DeploymentModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        specification = importlib.util.spec_from_file_location(
            "asphalt_deployment_under_test", APP_PATH
        )
        cls.app_module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(cls.app_module)
        cls.frame = pd.read_csv(PROJECT_ROOT / "train.csv")

    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(UPLOAD_FLAG, None)

    def make_app(self):
        app = AppTest.from_file(APP_PATH, default_timeout=120).run()
        self.assert_app_healthy(app)
        return app

    def assert_app_healthy(self, app):
        self.assertEqual([item.message for item in app.exception], [])
        self.assertEqual([item.value for item in app.error], [])
        self.assertEqual([item.value for item in app.warning], [])

    def navigate(self, app, page):
        app.sidebar.radio(key="workspace_page").set_value(page).run()
        self.assert_app_healthy(app)

    def model_package(self, value, token):
        features = list(self.frame.columns[:4])
        model = DummyRegressor(strategy="constant", constant=value)
        model.fit(self.frame[features].head(2), [value, value])
        return {
            "model": model,
            "features": features,
            "target": "C1",
            "target_unit": "",
            "token": token,
        }

    def assert_public_model_controls(self, app):
        self.assertEqual(len(app.get("file_uploader")), 0)
        self.assertFalse(any(radio.key == "prediction_source" for radio in app.radio))

    def test_upload_flag_defaults_off_and_accepts_only_explicit_true(self):
        self.assertFalse(self.app_module.model_upload_enabled())
        for value in ["true", " TRUE ", "TrUe"]:
            with self.subTest(value=value), patch.dict(os.environ, {UPLOAD_FLAG: value}):
                self.assertTrue(self.app_module.model_upload_enabled())
        for value in ["", "false", "1", "yes", "true-but-untrusted"]:
            with self.subTest(value=value), patch.dict(os.environ, {UPLOAD_FLAG: value}):
                self.assertFalse(self.app_module.model_upload_enabled())

    def test_default_prediction_guides_user_to_training_without_upload(self):
        app = self.make_app()
        with patch("joblib.load", side_effect=AssertionError("Public mode must not deserialize uploads.")) as loader:
            self.navigate(app, "性能预测")
            self.assert_public_model_controls(app)
            self.assertEqual(len(app.number_input), 0)
            app.button(key="go_to_training").click().run()
            self.assert_app_healthy(app)
            self.assertEqual(app.sidebar.radio(key="workspace_page").value, "模型训练")
            self.assertEqual(len(app.selectbox(key="train_target").options), 24)
            self.assertFalse(app.button(key="start_training").disabled)
            loader.assert_not_called()

    def test_public_mode_ignores_uploaded_cache_without_a_session_model(self):
        app = self.make_app()
        app.session_state["uploaded_model_cache"] = {
            "digest": "cached-upload",
            "package": self.model_package(99.0, "upload-only"),
        }
        app.session_state["saved_prediction_source"] = "上传模型文件"
        app.session_state["prediction_source"] = "上传模型文件"
        with patch("joblib.load", side_effect=AssertionError("Cached uploads must remain unreachable.")) as loader:
            self.navigate(app, "性能预测")
            self.assert_public_model_controls(app)
            self.assertEqual(len(app.number_input), 0)
            self.assertFalse(app.button(key="go_to_training").disabled)
            self.assertFalse(any(metric.label == "预测值" for metric in app.metric))
            loader.assert_not_called()

    def test_public_prediction_uses_session_model_and_keeps_it_across_navigation(self):
        app = self.make_app()
        session_package = self.model_package(12.5, "public-session")
        app.session_state["training_result"] = session_package
        app.session_state["uploaded_model_cache"] = {
            "digest": "stale-upload",
            "package": self.model_package(99.0, "stale-upload-model"),
        }
        app.session_state["saved_prediction_source"] = "上传模型文件"
        app.session_state["prediction_source"] = "上传模型文件"
        with patch("joblib.load", side_effect=AssertionError("Prediction must use the trained object directly.")) as loader:
            self.navigate(app, "性能预测")
            self.assert_public_model_controls(app)
            self.assertEqual(len(app.number_input), len(session_package["features"]))
            next(button for button in app.button if button.label == "计算预测结果").click().run()
            self.assert_app_healthy(app)
            prediction = app.session_state["prediction_result"]
            self.assertEqual(prediction["value"], 12.5)
            self.assertEqual(prediction["token"], "trained_public-session")
            self.assertEqual(prediction["target"], "C1")
            self.navigate(app, "数据总览")
            self.navigate(app, "性能预测")
            self.assert_public_model_controls(app)
            self.assertEqual(app.session_state["prediction_result"], prediction)
            self.assertTrue(any(metric.label == "预测值" for metric in app.metric))
            loader.assert_not_called()

    def test_disabling_trusted_uploads_hides_previous_uploaded_prediction(self):
        os.environ[UPLOAD_FLAG] = " true "
        app = self.make_app()
        app.session_state["uploaded_model_cache"] = {
            "digest": "trusted-upload",
            "package": self.model_package(9.25, "trusted-upload-model"),
        }
        self.navigate(app, "性能预测")
        self.assertEqual(len(app.get("file_uploader")), 1)
        self.assertEqual(app.radio(key="prediction_source").value, "上传模型文件")
        next(button for button in app.button if button.label == "计算预测结果").click().run()
        self.assert_app_healthy(app)
        self.assertEqual(app.session_state["prediction_result"]["value"], 9.25)
        self.assertTrue(any(metric.label == "预测值" for metric in app.metric))

        os.environ.pop(UPLOAD_FLAG)
        with patch("joblib.load", side_effect=AssertionError("Disabling uploads must remove the deserialization path.")) as loader:
            app.run()
            self.assert_app_healthy(app)
            self.assert_public_model_controls(app)
            self.assertEqual(len(app.number_input), 0)
            self.assertFalse(any(metric.label == "预测值" for metric in app.metric))
            loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
