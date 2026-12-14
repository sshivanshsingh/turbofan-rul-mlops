import os
import sys
from src.logger import logging
from src.exception import CustomException
import numpy as np
import pandas as pd
from dataclasses import dataclass

# Drop sensors with near-zero variance on FD001
DROP_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                "sensor_16", "sensor_18", "sensor_19"]

OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
FEATURE_COLS = [c for c in OP_COLS + SENSOR_COLS if c not in DROP_SENSORS]

@dataclass
class DataTransformationConfig:
    pass  # No preprocessor needed - XGBoost is scale-invariant and all features are numerical


class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()

    def initiate_transformation(self, train_path, test_path, rul_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            rul_df = pd.read_csv(rul_path)

            logging.info(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")

            # --- Training data ---
            X_train = train_df[FEATURE_COLS]
            y_train = train_df['RUL']

            # --- Test data ---
            # For test data, take the last cycle of each engine
            # (that's the point where we predict RUL)
            test_last = test_df.groupby('unit_id').last().reset_index()
            X_test = test_last[FEATURE_COLS]

            # Ground truth RUL for test engines
            y_test = rul_df['RUL'].values

            logging.info(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
            logging.info(f"y_train range: {y_train.min()} - {y_train.max()}")
            logging.info(f"y_test range: {y_test.min()} - {y_test.max()}")

            # Combine features and target into arrays
            train_arr = np.c_[X_train.values, y_train.values]
            test_arr = np.c_[X_test.values, y_test]

            logging.info("Data transformation completed successfully")

            return train_arr, test_arr

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    from src.components.data_ingestion import DataIngestion

    obj = DataIngestion()
    train_path, test_path, rul_path = obj.initiate_data_ingestion()

    dt = DataTransformation()
    train_arr, test_arr = dt.initiate_transformation(train_path, test_path, rul_path)

    print(f"Train array shape: {train_arr.shape}")
    print(f"Test array shape: {test_arr.shape}")