import os
import sys
from dataclasses import dataclass
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object
from src.mlops.mlflow_manager import MLflowManager

@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()
        try:
            self.mlflow_manager = MLflowManager()
            self.mlflow_enabled = True
            logging.info("MLflow integration enabled")
        except Exception as e:
            logging.warning(f"MLflow initialization failed: {e}. Continuing without MLflow.")
            self.mlflow_enabled = False

    def initiate_model_training(self, train_array, test_array):
        try:
            logging.info("Splitting features and target")
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            # Train XGBoost regressor for RUL prediction
            model = XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )

            logging.info("Training XGBoost model")
            model.fit(X_train, y_train)

            # Evaluate
            y_pred = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            logging.info(f"Test RMSE: {rmse:.4f} cycles")

            # Save model
            save_object(
                file_path=self.config.trained_model_file_path,
                obj=model
            )
            logging.info(f"Model saved to {self.config.trained_model_file_path}")

            # Log to MLflow
            if self.mlflow_enabled:
                try:
                    metrics = {"rmse": rmse}
                    params = {
                        "model_type": "XGBRegressor",
                        "n_estimators": 200,
                        "max_depth": 6,
                        "learning_rate": 0.05,
                        "subsample": 0.8
                    }
                    run_id = self.mlflow_manager.log_model_training(
                        model=model,
                        model_name="XGBRegressor",
                        metrics=metrics,
                        params=params,
                        artifacts_dict={"model_artifacts": "artifacts"}
                    )
                    if run_id:
                        self.mlflow_manager.register_best_model(
                            model_name="XGBRegressor",
                            run_id=run_id,
                            stage="Production"
                        )
                except Exception as e:
                    logging.warning(f"MLflow logging failed: {e}")

            return rmse

        except Exception as e:
            raise CustomException(e, sys)