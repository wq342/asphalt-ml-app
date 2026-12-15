"""Interaction checks for the Streamlit workbench.

Run with ``python -B -m unittest discover -s tests -v``.
"""

import hashlib
import io
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
DATA_PATH = PROJECT_ROOT / "train.csv"


class WorkbenchInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = pd.read_csv(DATA_PATH)
        cls.original_hashes = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (APP_PATH, DATA_PATH)
        }

    @classmethod
    def tearDownClass(cls):
        for path, original_hash in cls.original_hashes.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != original_hash:
                raise AssertionError(f"Interaction tests changed {path.name}.")

    def setUp(self):
        self.app = AppTest.from_file(APP_PATH, default_timeout=120).run()
        self.assert_no_exceptions()

    def assert_no_exceptions(self):
        messages = [str(exception.message) for exception in self.app.exception]
        self.assertEqual(messages, [], "\n".join(messages))
        warnings = [warning.value for warning in self.app.warning]
        self.assertEqual(warnings, [], "\n".join(warnings))

    def navigate(self, page):
        self.app.sidebar.radio(key="workspace_page").set_value(page).run()
        self.assert_no_exceptions()

    def test_01_overview_displays_the_original_data(self):
        self.assertEqual(
            self.app.sidebar.radio(key="workspace_page").value, "数据总览"
        )
        displayed = self.app.dataframe[0].value
        self.assertEqual(displayed.shape, (10, len(self.frame.columns)))
        pd.testing.assert_frame_equal(
            displayed.reset_index(drop=True),
            self.frame.head(10).reset_index(drop=True),
            check_dtype=False,
        )
        self.assertEqual(self.app.session_state["data_page"], 1)
        self.assertTrue(self.app.button(key="previous_page").disabled)

    def test_02_search_uses_visible_columns_and_can_be_reset(self):
        column = "asphaltenes"
        keyword = str(self.frame[column].iloc[0])
        self.app.multiselect(key="visible_columns").set_value([column]).run()
        self.app.text_input(key="data_search").set_value(keyword).run()
        self.assert_no_exceptions()

        expected = self.frame[[column]]
        expected = expected[
            expected[column].astype(str).str.contains(keyword, case=False, regex=False)
        ]
        displayed = self.app.dataframe[0].value
        self.assertGreater(len(expected), 0)
        pd.testing.assert_frame_equal(
            displayed.reset_index(drop=True),
            expected.head(10).reset_index(drop=True),
            check_dtype=False,
        )

        self.app.button(key="reset_filters").click().run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.text_input(key="data_search").value, "")
        self.assertEqual(self.app.multiselect(key="visible_columns").value, [])
        self.assertEqual(self.app.session_state["data_page"], 1)
        self.assertEqual(len(self.app.dataframe[0].value.columns), len(self.frame.columns))

    def test_03_pagination_stays_valid_when_page_size_changes(self):
        self.app.button(key="next_page").click().run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.session_state["data_page"], 2)
        pd.testing.assert_frame_equal(
            self.app.dataframe[0].value.reset_index(drop=True),
            self.frame.iloc[10:20].reset_index(drop=True),
            check_dtype=False,
        )

        self.app.session_state["data_page"] = math.ceil(len(self.frame) / 10)
        self.app.run()
        self.assert_no_exceptions()
        self.assertTrue(self.app.button(key="next_page").disabled)

        self.app.selectbox(key="data_page_size").set_value(50).run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.session_state["data_page"], 1)
        self.assertEqual(len(self.app.dataframe[0].value), 50)

    def test_04_empty_search_resets_the_page_without_an_error(self):
        self.app.button(key="next_page").click().run()
        self.app.text_input(key="data_search").set_value(
            "__no_matching_asphalt_sample__"
        ).run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.session_state["data_page"], 1)
        if self.app.dataframe:
            self.assertTrue(self.app.dataframe[0].value.empty)

        self.app.button(key="reset_filters").click().run()
        self.assert_no_exceptions()
        self.assertEqual(len(self.app.dataframe[0].value), 10)

    @patch.dict(os.environ, {"ASPHALT_ALLOW_MODEL_UPLOAD": "true"})
    def test_05_prediction_without_training_offers_model_upload(self):
        self.navigate("性能预测")
        self.assertEqual(
            self.app.radio(key="prediction_source").value, "上传模型文件"
        )
        self.assertEqual(len(self.app.get("file_uploader")), 1)
        self.assertEqual(len(self.app.error), 0)

    @patch.dict(os.environ, {"ASPHALT_ALLOW_MODEL_UPLOAD": "true"})
    def test_06_training_results_survive_reruns_and_support_prediction(self):
        self.navigate("模型训练")
        self.assertEqual(self.app.slider(key="train_n_estimators").value, 200)
        self.assertEqual(self.app.slider(key="train_test_size").value, 0.2)

        self.app.selectbox(key="train_model_type").set_value("Random Forest").run()
        self.app.slider(key="train_n_estimators").set_value(50)
        self.app.slider(key="train_depth_rf").set_value(3)
        self.app.button(key="start_training").click().run(timeout=120)
        self.assert_no_exceptions()

        result = self.app.session_state["training_result"]
        self.assertEqual(result["features"], list(self.frame.columns[:92]))
        self.assertEqual(result["model_type"], "Random Forest")
        self.assertEqual(result["model"].n_estimators, 50)
        self.assertEqual(result["model"].max_depth, 3)
        self.assertEqual(result["model"].random_state, 42)
        self.assertEqual(result["train_rows"] + result["test_rows"], len(self.frame))
        self.assertTrue(math.isfinite(result["r2"]))
        self.assertTrue(math.isfinite(result["rmse"]))
        self.assertEqual(len(result["y_true"]), result["test_rows"])
        self.assertEqual(len(result["y_pred"]), result["test_rows"])

        exported = joblib.load(io.BytesIO(result["model_bytes"]))
        self.assertEqual(exported["features"], result["features"])
        self.assertEqual(exported["target"], result["target"])
        self.assertTrue(callable(exported["model"].predict))

        self.app.slider(key="train_n_estimators").set_value(100).run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.slider(key="train_n_estimators").value, 100)
        self.app.selectbox(key="train_target").set_value("64-G*/sin").run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.selectbox(key="train_target").value, "64-G*/sin")
        self.app.slider(key="train_depth_rf").set_value(7).run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.slider(key="train_depth_rf").value, 7)
        self.assertIs(self.app.session_state["training_result"]["model"], result["model"])
        self.assertEqual(self.app.session_state["training_result"]["model"].n_estimators, 50)
        self.assertTrue(
            any("上一次训练结果" in info.value for info in self.app.info),
            "Changing parameters should identify the displayed result as an earlier run.",
        )

        self.navigate("数据总览")
        self.navigate("模型训练")
        self.assertEqual(self.app.selectbox(key="train_target").value, "64-G*/sin")
        self.assertEqual(self.app.selectbox(key="train_model_type").value, "Random Forest")
        self.assertEqual(self.app.slider(key="train_n_estimators").value, 100)
        self.assertEqual(self.app.slider(key="train_depth_rf").value, 7)

        self.app.selectbox(key="train_model_type").set_value("XGBoost").run()
        self.app.slider(key="train_depth_xgb").set_value(6)
        self.app.slider(key="train_learning_rate").set_value(0.15).run()
        self.assert_no_exceptions()
        self.app.selectbox(key="train_model_type").set_value("Random Forest").run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.slider(key="train_depth_rf").value, 7)
        self.app.selectbox(key="train_model_type").set_value("XGBoost").run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.slider(key="train_depth_xgb").value, 6)
        self.assertAlmostEqual(self.app.slider(key="train_learning_rate").value, 0.15)
        self.app.selectbox(key="train_model_type").set_value("Random Forest").run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.selectbox(key="train_target").value, "64-G*/sin")
        self.assertEqual(self.app.slider(key="train_n_estimators").value, 100)
        self.assertEqual(self.app.slider(key="train_depth_rf").value, 7)

        self.app.button(key="use_trained_model").click().run()
        self.assert_no_exceptions()
        self.assertEqual(
            self.app.sidebar.radio(key="workspace_page").value, "性能预测"
        )
        self.assertEqual(
            self.app.radio(key="prediction_source").value, "本次训练模型"
        )
        self.assertEqual(len(self.app.number_input), len(result["features"]))

        submit = next(
            button for button in self.app.button if button.label == "计算预测结果"
        )
        submit.click().run()
        self.assert_no_exceptions()
        prediction = self.app.session_state["prediction_result"]
        self.assertTrue(math.isfinite(prediction["value"]))
        self.assertEqual(prediction["target"], result["target"])
        means = pd.DataFrame([self.frame[result["features"]].mean()])
        expected_prediction = float(result["model"].predict(means)[0])
        self.assertAlmostEqual(prediction["value"], expected_prediction, places=8)

        self.app.run()
        self.assert_no_exceptions()
        self.assertEqual(self.app.session_state["prediction_result"], prediction)
        self.navigate("数据总览")
        self.navigate("模型训练")
        self.assertIs(self.app.session_state["training_result"]["model"], result["model"])
        self.assertEqual(self.app.selectbox(key="train_target").value, "64-G*/sin")
        self.assertEqual(self.app.selectbox(key="train_model_type").value, "Random Forest")
        self.assertEqual(self.app.slider(key="train_n_estimators").value, 100)
        self.assertEqual(self.app.slider(key="train_depth_rf").value, 7)

    @patch.dict(os.environ, {"ASPHALT_ALLOW_MODEL_UPLOAD": "true"})
    def test_07_legacy_upload_cache_and_source_survive_navigation(self):
        features = list(self.frame.columns[:4])
        model = DummyRegressor(strategy="constant", constant=12.5)
        model.fit(self.frame[features].head(2), [12.5, 12.5])
        legacy_package = {"model": model, "features": features}
        buffer = io.BytesIO()
        joblib.dump(legacy_package, buffer)
        digest = hashlib.sha256(buffer.getvalue()).hexdigest()
        self.app.session_state["uploaded_model_cache"] = {
            "digest": digest,
            "package": legacy_package,
        }
        self.app.session_state["training_result"] = {
            **legacy_package,
            "token": "available-session-model",
        }

        self.navigate("性能预测")
        self.app.radio(key="prediction_source").set_value("上传模型文件").run()
        self.assert_no_exceptions()
        self.assertEqual(
            self.app.radio(key="prediction_source").value, "上传模型文件"
        )
        self.assertEqual(len(self.app.number_input), len(features))
        self.assertEqual(len(self.app.error), 0)
        submit = next(
            button for button in self.app.button if button.label == "计算预测结果"
        )
        submit.click().run()
        self.assert_no_exceptions()
        prediction = self.app.session_state["prediction_result"]
        self.assertEqual(prediction["value"], 12.5)
        self.assertIsNone(prediction["target"])
        self.assertEqual(prediction["token"], f"uploaded_{digest[:12]}")
        self.assertTrue(any(metric.label == "预测值" for metric in self.app.metric))

        self.navigate("数据总览")
        self.navigate("性能预测")
        self.assertEqual(
            self.app.radio(key="prediction_source").value, "上传模型文件"
        )
        self.assertEqual(len(self.app.number_input), len(features))
        self.assertEqual(
            self.app.session_state["uploaded_model_cache"]["digest"], digest
        )
        self.assertEqual(self.app.session_state["prediction_result"], prediction)
        self.assertTrue(any(metric.label == "预测值" for metric in self.app.metric))

        replacement_digest = hashlib.sha256(b"replacement-model-token").hexdigest()
        self.app.session_state["uploaded_model_cache"] = {
            "digest": replacement_digest,
            "package": legacy_package,
        }
        self.app.run()
        self.assert_no_exceptions()
        self.assertEqual(len(self.app.number_input), len(features))
        self.assertTrue(
            all(replacement_digest[:12] in widget.key for widget in self.app.number_input)
        )
        self.assertFalse(any(metric.label == "预测值" for metric in self.app.metric))


if __name__ == "__main__":
    unittest.main()
