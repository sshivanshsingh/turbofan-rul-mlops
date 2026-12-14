import os
import sys
import pandas as pd
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.logger import logging
from src.exception import CustomException

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# Feature columns same as rest of project
DROP_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                "sensor_16", "sensor_18", "sensor_19"]
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
FEATURE_COLS = [c for c in OP_COLS + SENSOR_COLS if c not in DROP_SENSORS]


class DriftDetector:
    def __init__(self, reference_data: pd.DataFrame):
        self.reference_data = reference_data[FEATURE_COLS].copy()
        logging.info(f"DriftDetector initialized with {len(reference_data)} reference samples")

    def check_drift(self, current_data: pd.DataFrame, save_path: str = "reports/drift_report.html"):
        try:
            current = current_data[FEATURE_COLS].copy()

            report = Report(metrics=[DataDriftPreset()])

            report.run(
                reference_data=self.reference_data,
                current_data=current
            )

            # Save HTML report
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            report.save_html(save_path)
            logging.info(f"Drift report saved to {save_path}")

            # Get structured results
            results = report.as_dict()
            drift_detected = results["metrics"][0]["result"]["dataset_drift"]
            num_drifted = results["metrics"][0]["result"]["number_of_drifted_columns"]
            total = results["metrics"][0]["result"]["number_of_columns"]

            logging.info(f"Drift detected: {drift_detected}")

            return {
                "drift_detected": drift_detected,
                "report_path": save_path,
                "num_features_drifted": num_drifted,
                "total_features": total
            }

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    train_df = pd.read_csv("artifacts/train.csv")
    detector = DriftDetector(reference_data=train_df)

    test_df = pd.read_csv("artifacts/test.csv")
    result = detector.check_drift(current_data=test_df)

    print(f"Drift detected: {result['drift_detected']}")
    print(f"Features drifted: {result['num_features_drifted']} / {result['total_features']}")
    print(f"Report saved at: {result['report_path']}")