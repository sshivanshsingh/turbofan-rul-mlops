import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.logger import logging
from src.exception import CustomException
from dataclasses import dataclass
import pandas as pd
import numpy as np

@dataclass
class DataIngestionConfig:
    train_data_path: str = os.path.join('artifacts', 'train.csv')
    test_data_path: str = os.path.join('artifacts', 'test.csv')
    rul_data_path: str = os.path.join('artifacts', 'rul.csv')

# C-MAPSS column names
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
INDEX_COLS = ["unit_id", "cycle"]
ALL_COLS = INDEX_COLS + OP_COLS + SENSOR_COLS

# Drop sensors with near-zero variance on FD001
DROP_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                "sensor_16", "sensor_18", "sensor_19"]

FEATURE_COLS = [c for c in OP_COLS + SENSOR_COLS if c not in DROP_SENSORS]

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Starting NASA C-MAPSS data ingestion")
        try:
            train_path = os.path.join('Data', 'nasa_cmapss', 'CMaps', 'train_FD001.txt')
            test_path = os.path.join('Data', 'nasa_cmapss', 'CMaps', 'test_FD001.txt')
            rul_path = os.path.join('Data', 'nasa_cmapss', 'CMaps', 'RUL_FD001.txt')

            # Load training data
            train_df = pd.read_csv(train_path, sep=r'\s+', header=None, names=ALL_COLS)
            test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=ALL_COLS)
            rul_df = pd.read_csv(rul_path, sep=r'\s+', header=None, names=['RUL'])

            logging.info(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")

            # Compute RUL for training data
            max_cycles = train_df.groupby('unit_id')['cycle'].max().reset_index()
            max_cycles.columns = ['unit_id', 'max_cycle']
            train_df = train_df.merge(max_cycles, on='unit_id')
            train_df['RUL'] = train_df['max_cycle'] - train_df['cycle']
            train_df.drop('max_cycle', axis=1, inplace=True)

            # Clip RUL at 125 cycles (standard practice for C-MAPSS)
            train_df['RUL'] = train_df['RUL'].clip(upper=125)

            logging.info(f"RUL computed. Max: {train_df['RUL'].max()}, Min: {train_df['RUL'].min()}")

            # Save artifacts
            os.makedirs('artifacts', exist_ok=True)
            train_df.to_csv(self.ingestion_config.train_data_path, index=False)
            test_df.to_csv(self.ingestion_config.test_data_path, index=False)
            rul_df.to_csv(self.ingestion_config.rul_data_path, index=False)

            logging.info("Data ingestion completed successfully")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
                self.ingestion_config.rul_data_path
            )

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == '__main__':
    obj = DataIngestion()
    train_path, test_path, rul_path = obj.initiate_data_ingestion()
    print(f"Train: {train_path}")
    print(f"Test: {test_path}")
    print(f"RUL: {rul_path}")