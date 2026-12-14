import sys
import pandas as pd
import numpy as np
import os
from src.exception import CustomException
from src.utils import load_object
from src.logger import logging

# Same feature columns as data_transformation.py
DROP_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                "sensor_16", "sensor_18", "sensor_19"]
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
FEATURE_COLS = [c for c in OP_COLS + SENSOR_COLS if c not in DROP_SENSORS]


class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            model_path = os.path.join("artifacts", "model.pkl")

            logging.info("Loading model")
            model = load_object(file_path=model_path)

            logging.info("Making RUL prediction")
            preds = model.predict(features)

            # Clip prediction to valid range
            preds = np.clip(preds, 0, 125)

            logging.info(f"Predicted RUL: {preds[0]:.1f} cycles")

            return preds, None

        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    def __init__(self, op_setting_1: float, op_setting_2: float,
                 op_setting_3: float, **sensor_readings):
        self.op_setting_1 = op_setting_1
        self.op_setting_2 = op_setting_2
        self.op_setting_3 = op_setting_3
        self.sensor_readings = sensor_readings

    def get_data_as_data_frame(self):
        try:
            data = {
                "op_setting_1": [self.op_setting_1],
                "op_setting_2": [self.op_setting_2],
                "op_setting_3": [self.op_setting_3],
            }
            for col in FEATURE_COLS:
                if col.startswith("sensor_"):
                    data[col] = [self.sensor_readings.get(col, 0.0)]

            df = pd.DataFrame(data)
            return df[FEATURE_COLS]

        except Exception as e:
            raise CustomException(e, sys)