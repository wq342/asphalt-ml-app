"""Target selection, data preparation, and prediction integration checks."""

import hashlib
import importlib.util
import io
import math
from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
DATA_PATH = PROJECT_ROOT / "train.csv"
TEMPERATURE_TARGETS = [
    "42-G*/sin", "46-G*/sin", "52-G*/sin", "58-G*/sin",
    "64-G*/sin", "70-G*/sin", "76-G*/sin",
]
ADDITIONAL_TARGETS = [
    "C1", "C2", "τmax", "α.1", "|G*|initial", "Df", "k", "Damage level",
    "shear viscosity", "creep recovery（0.1）", "creep recovery（3.2）",
    "Irrecoverable compliance（0.1）", "Irrecoverable compliance（3.2）",
    "E1", "E2", "η1", "η2",
]
PERCENT_TARGETS = {"creep recovery（0.1）", "creep recovery（3.2）"}
INCOMPLETE_TARGETS = {"E1", "E2", "η1", "η2"}


def load_app_module():
    specification = importlib.util.spec_from_file_location(
        "asphalt_targets_under_test", APP_PATH
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


class TargetPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_module = load_app_module()
        cls.frame = pd.read_csv(DATA_PATH)
        cls.original_data_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        if hashlib.sha256(DATA_PATH.read_bytes()).hexdigest() != cls.original_data_hash:
            raise AssertionError("Target tests changed train.csv.")

    def test_all_24_targets_map_to_the_correct_columns_and_labels(self):
        module = self.app_module
        self.assertEqual(module.TEMPERATURE_TARGETS, TEMPERATURE_TARGETS)
        self.assertEqual(module.ADDITIONAL_TARGETS, ADDITIONAL_TARGETS)
        self.assertEqual(module.TARGET_OPTIONS, TEMPERATURE_TARGETS + ADDITIONAL_TARGETS)
        self.assertEqual(len(set(module.TARGET_OPTIONS)), 24)
        self.assertTrue(set(module.TARGET_OPTIONS).issubset(self.frame.columns))
        self.assertFalse(set(module.TARGET_OPTIONS).intersection(self.frame.columns[:92]))
        self.assertEqual(module.target_label("α.1"), "α")
        self.assertIn("α", self.frame.columns[:92])
        self.assertNotIn("α.1", self.frame.columns[:92])
        for target in TEMPERATURE_TARGETS:
            self.assertIn("℃", module.target_label(target))
        for target in ADDITIONAL_TARGETS:
            with self.subTest(target=target):
                self.assertNotIn("℃", module.target_label(target))
                self.assertEqual(module.target_unit(target), "%" if target in PERCENT_TARGETS else "")

    def test_every_real_target_prepares_finite_aligned_samples_without_mutation(self):
        original = self.frame.copy(deep=True)
        for target in TEMPERATURE_TARGETS + ADDITIONAL_TARGETS:
            with self.subTest(target=target):
                X, y, summary = self.app_module.prepare_training_data(self.frame, target)
                expected_rows = 2472 if target in INCOMPLETE_TARGETS else 2652
                self.assertEqual(len(X), expected_rows)
                self.assertEqual(len(y), expected_rows)
                self.assertEqual(list(X.columns), list(self.frame.columns[:92]))
                self.assertTrue(X.index.equals(y.index))
                self.assertTrue(np.isfinite(X.to_numpy(dtype=float)).all())
                self.assertTrue(np.isfinite(y.to_numpy(dtype=float)).all())
                self.assertEqual(summary["total_rows"], 2652)
                self.assertEqual(summary["valid_rows"], expected_rows)
                self.assertEqual(summary["dropped_rows"], 2652 - expected_rows)
                self.assertEqual(summary["unit"], "%" if target in PERCENT_TARGETS else "")
                pd.testing.assert_frame_equal(
                    X, self.frame.loc[y.index, self.frame.columns[:92]], check_dtype=False
                )
        pd.testing.assert_frame_equal(self.frame, original)

    def test_percent_strings_and_plain_numbers_keep_percentage_point_scale(self):
        target = "creep recovery（0.1）"
        frame = self.frame.head(6).copy()
        frame.index = [31, 13, 90, 6, 51, 88]
        frame[target] = pd.Series(
            ["15.57%", 12.3, " 9.5％ ", "0%", " 17.2 ", None],
            index=frame.index,
            dtype=object,
        )
        X, y, summary = self.app_module.prepare_training_data(frame, target)
        self.assertEqual(y.index.tolist(), [31, 13, 90, 6, 51])
        np.testing.assert_allclose(y.to_numpy(), [15.57, 12.3, 9.5, 0.0, 17.2])
        self.assertTrue(X.index.equals(y.index))
        self.assertEqual(summary["unit"], "%")
        self.assertEqual(summary["dropped_rows"], 1)

    def test_filtering_uses_only_the_selected_target_and_keeps_row_alignment(self):
        frame = self.frame.head(6).copy()
        frame.index = [101, 7, 309, 24, 55, 602]
        frame["E1"] = pd.Series(
            [1.0, None, "invalid", 4.0, np.inf, 6.0], index=frame.index, dtype=object
        )
        frame["E2"] = np.nan
        _, full_y, _ = self.app_module.prepare_training_data(frame, "C1")
        self.assertEqual(len(full_y), 6)

        # An invalid feature in a row without a target does not enter training.
        frame.loc[7, frame.columns[0]] = np.nan
        X, y, summary = self.app_module.prepare_training_data(frame, "E1")
        self.assertEqual(y.index.tolist(), [101, 24, 602])
        np.testing.assert_allclose(y.to_numpy(), [1.0, 4.0, 6.0])
        pd.testing.assert_frame_equal(
            X, frame.loc[[101, 24, 602], frame.columns[:92]], check_dtype=False
        )
        self.assertEqual(summary["dropped_rows"], 3)

    def test_invalid_input_features_and_target_selection_fail_clearly(self):
        for invalid_value in ["invalid", np.nan, np.inf]:
            with self.subTest(feature_value=invalid_value):
                frame = self.frame.head(10).copy()
                feature = frame.columns[0]
                frame[feature] = frame[feature].astype(object)
                frame.loc[frame.index[0], feature] = invalid_value
                with self.assertRaisesRegex(ValueError, "输入特征"):
                    self.app_module.prepare_training_data(frame, "C1")

        with self.assertRaises(ValueError):
            self.app_module.prepare_training_data(self.frame, "unknown_target")
        with self.assertRaises(ValueError):
            self.app_module.prepare_training_data(self.frame, "α")
        with self.assertRaises(ValueError):
            self.app_module.prepare_training_data(self.frame.drop(columns="C1"), "C1")
        reordered = self.frame[["C1"] + [name for name in self.frame.columns if name != "C1"]]
        with self.assertRaisesRegex(ValueError, "输入特征"):
            self.app_module.prepare_training_data(reordered, "C1")

    def test_small_targets_and_unusable_splits_fail_before_model_training(self):
        with self.assertRaisesRegex(ValueError, "3"):
            self.app_module.prepare_training_data(self.frame.head(2), "C1")
        for row_count, test_size in [(3, 0.4), (4, 0.2)]:
            with self.subTest(row_count=row_count, test_size=test_size):
                with self.assertRaisesRegex(ValueError, "至少 2"):
                    self.app_module.train_model(
                        self.frame.head(row_count), "C1", "Random Forest", test_size, 50, 3
                    )

    def test_constant_numeric_targets_remain_supported(self):
        frame = self.frame.head(6).copy()
        frame["C1"] = 1.25
        result = self.app_module.train_model(frame, "C1", "Random Forest", 0.4, 50, 3)
        np.testing.assert_allclose(result["y_pred"], 1.25)
        self.assertEqual(result["rmse"], 0.0)

    def test_new_targets_train_with_both_algorithms_and_round_trip_models(self):
        configurations = [
            ("α.1", "Random Forest", None),
            ("creep recovery（3.2）", "XGBoost", 0.1),
        ]
        for target, algorithm, learning_rate in configurations:
            with self.subTest(target=target, algorithm=algorithm):
                result = self.app_module.train_model(
                    self.frame, target, algorithm, 0.2, 50, 3, learning_rate
                )
                self.assertEqual(result["target"], target)
                self.assertEqual(result["features"], list(self.frame.columns[:92]))
                self.assertTrue(math.isfinite(result["r2"]))
                self.assertTrue(math.isfinite(result["rmse"]))
                self.assertEqual(result["data_summary"]["valid_rows"], 2652)
                expected_unit = "%" if target in PERCENT_TARGETS else ""
                self.assertEqual(result["target_unit"], expected_unit)
                package = self.app_module.load_model_package(result["model_bytes"], self.frame)
                self.assertEqual(package["target"], target)
                self.assertEqual(package["target_unit"], expected_unit)
                self.assertEqual(package["data_summary"], result["data_summary"])
                means = pd.DataFrame([self.frame[result["features"]].mean()])
                np.testing.assert_allclose(
                    package["model"].predict(means), result["model"].predict(means),
                    rtol=0, atol=0,
                )

    def test_legacy_packages_infer_percent_units_and_allow_missing_target(self):
        features = list(self.frame.columns[:4])
        model = DummyRegressor(strategy="constant", constant=13.5)
        model.fit(self.frame[features].head(2), [13.5, 13.5])
        for target, expected_unit in [(None, ""), ("creep recovery（0.1）", "%")]:
            with self.subTest(target=target):
                package = {"model": model, "features": features}
                if target is not None:
                    package["target"] = target
                buffer = io.BytesIO()
                joblib.dump(package, buffer)
                restored = self.app_module.load_model_package(buffer.getvalue(), self.frame)
                self.assertEqual(restored.get("target_unit", ""), expected_unit)
                self.assertEqual(float(restored["model"].predict(self.frame[features].head(1))[0]), 13.5)


class TargetInterfaceTests(unittest.TestCase):
    def assert_app_healthy(self, app):
        self.assertEqual([exception.message for exception in app.exception], [])
        self.assertEqual([warning.value for warning in app.warning], [])
        self.assertEqual([error.value for error in app.error], [])

    def make_training_app(self, target):
        app = AppTest.from_file(APP_PATH, default_timeout=120).run()
        self.assert_app_healthy(app)
        target_metric = next(metric for metric in app.metric if metric.label == "预测目标")
        self.assertEqual(target_metric.value.replace(",", ""), "24")
        app.sidebar.radio(key="workspace_page").set_value("模型训练").run()
        self.assertEqual(len(app.selectbox(key="train_target").options), 24)
        app.selectbox(key="train_target").set_value(target).run()
        app.selectbox(key="train_model_type").set_value("Random Forest").run()
        app.slider(key="train_n_estimators").set_value(50)
        app.slider(key="train_depth_rf").set_value(3)
        app.button(key="start_training").click().run(timeout=120)
        self.assert_app_healthy(app)
        return app

    def test_percent_target_training_and_prediction_keep_percent_units(self):
        target = "creep recovery（0.1）"
        app = self.make_training_app(target)
        result = app.session_state["training_result"]
        self.assertEqual(result["target"], target)
        self.assertEqual(result["data_summary"]["valid_rows"], 2652)
        self.assertEqual(result["target_unit"], "%")
        app.button(key="use_trained_model").click().run()
        self.assert_app_healthy(app)
        self.assertEqual(len(app.number_input), 92)
        next(button for button in app.button if button.label == "计算预测结果").click().run()
        self.assert_app_healthy(app)
        prediction = app.session_state["prediction_result"]
        self.assertEqual(prediction["target"], target)
        self.assertEqual(prediction["unit"], "%")
        self.assertTrue(math.isfinite(prediction["value"]))
        value_metric = next(metric for metric in app.metric if metric.label == "预测值")
        self.assertIn("%", value_metric.value)
        app.sidebar.radio(key="workspace_page").set_value("数据总览").run()
        app.sidebar.radio(key="workspace_page").set_value("性能预测").run()
        self.assert_app_healthy(app)
        self.assertEqual(app.session_state["prediction_result"], prediction)
        value_metric = next(metric for metric in app.metric if metric.label == "预测值")
        self.assertIn("%", value_metric.value)

    def test_incomplete_e1_target_trains_only_on_its_available_samples(self):
        app = self.make_training_app("E1")
        result = app.session_state["training_result"]
        self.assertEqual(result["data_summary"]["valid_rows"], 2472)
        self.assertEqual(result["data_summary"]["dropped_rows"], 180)
        self.assertEqual(result["train_rows"] + result["test_rows"], 2472)
        self.assertEqual(result["target_unit"], "")
        app.button(key="use_trained_model").click().run()
        next(button for button in app.button if button.label == "计算预测结果").click().run()
        self.assert_app_healthy(app)
        prediction = app.session_state["prediction_result"]
        self.assertEqual(prediction["target"], "E1")
        self.assertEqual(prediction["unit"], "")
        self.assertTrue(math.isfinite(prediction["value"]))
        value_metric = next(metric for metric in app.metric if metric.label == "预测值")
        self.assertNotIn("%", value_metric.value)


if __name__ == "__main__":
    unittest.main()
