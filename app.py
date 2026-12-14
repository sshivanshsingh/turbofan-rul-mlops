from fastapi import FastAPI, Request, Form, HTTPException, Depends
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app
import numpy as np
import pandas as pd
import os
from datetime import datetime
import traceback
import time
from pydantic import BaseModel

from src.pipeline.predict_pipeline import CustomData, PredictPipeline, FEATURE_COLS
from src.logger import logging
from src.exception import CustomException

# Create FastAPI app
app = FastAPI(
    title="Turbofan RUL Prediction System",
    description="NASA C-MAPSS turbofan engine Remaining Useful Life prediction",
    version="2.0.0"
)

# Prometheus metrics
PREDICTION_COUNTER = Counter("rul_predictions_total", "Total RUL predictions made")
PREDICTION_LATENCY = Histogram("prediction_latency_seconds", "Prediction latency")
PREDICTED_RUL = Gauge("predicted_rul_cycles", "Last predicted RUL value")

# Mount Prometheus metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


def get_pipeline() -> PredictPipeline:
    try:
        pipeline = PredictPipeline()
        logging.info("Prediction pipeline loaded successfully.")
        return pipeline
    except Exception as e:
        logging.error(f"Failed to load prediction pipeline: {str(e)}")
        raise HTTPException(status_code=503, detail="Prediction system unavailable.")


class PredictionRequest(BaseModel):
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_17: float
    sensor_20: float
    sensor_21: float


class PredictionResponse(BaseModel):
    predicted_rul: float
    status: str
    timestamp: str
    model_version: str = "v2.0.0"


@app.on_event("startup")
async def startup_event():
    logging.info("Starting Turbofan RUL FastAPI application...")
    if not os.path.exists("artifacts/model.pkl"):
        error_msg = "FATAL: Model artifacts not found."
        logging.error(error_msg)
        raise RuntimeError(error_msg)
    logging.info("Model artifacts found. Application ready.")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/predictdata", response_class=HTMLResponse)
async def predict_form(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})


@app.post("/predictdata", response_class=HTMLResponse)
async def predict_datapoint(
    request: Request,
    pipeline: PredictPipeline = Depends(get_pipeline),
    op_setting_1: float = Form(...),
    op_setting_2: float = Form(...),
    op_setting_3: float = Form(...),
    sensor_2: float = Form(...),
    sensor_3: float = Form(...),
    sensor_4: float = Form(...),
    sensor_7: float = Form(...),
    sensor_8: float = Form(...),
    sensor_9: float = Form(...),
    sensor_11: float = Form(...),
    sensor_12: float = Form(...),
    sensor_13: float = Form(...),
    sensor_14: float = Form(...),
    sensor_15: float = Form(...),
    sensor_17: float = Form(...),
    sensor_20: float = Form(...),
    sensor_21: float = Form(...)
):
    try:
        start = time.time()

        data = CustomData(
            op_setting_1=op_setting_1,
            op_setting_2=op_setting_2,
            op_setting_3=op_setting_3,
            sensor_2=sensor_2,
            sensor_3=sensor_3,
            sensor_4=sensor_4,
            sensor_7=sensor_7,
            sensor_8=sensor_8,
            sensor_9=sensor_9,
            sensor_11=sensor_11,
            sensor_12=sensor_12,
            sensor_13=sensor_13,
            sensor_14=sensor_14,
            sensor_15=sensor_15,
            sensor_17=sensor_17,
            sensor_20=sensor_20,
            sensor_21=sensor_21
        )

        pred_df = data.get_data_as_data_frame()
        preds, _ = pipeline.predict(pred_df)
        rul = round(float(preds[0]), 1)

        # Update Prometheus metrics
        PREDICTION_COUNTER.inc()
        PREDICTION_LATENCY.observe(time.time() - start)
        PREDICTED_RUL.set(rul)

        # Determine engine status
        if rul <= 20:
            status = f"CRITICAL — Replace immediately. Only {rul} cycles remaining."
        elif rul <= 50:
            status = f"WARNING — Schedule maintenance soon. {rul} cycles remaining."
        else:
            status = f"HEALTHY — Engine operating normally. {rul} cycles remaining."

        return templates.TemplateResponse("home.html", {
            "request": request,
            "results": status
        })

    except Exception as e:
        logging.error(f"Prediction error: {traceback.format_exc()}")
        return templates.TemplateResponse("home.html", {
            "request": request,
            "results": "Error: Please check your input values."
        })


@app.get("/health")
async def health_check():
    model_exists = os.path.exists("artifacts/model.pkl")
    return {
        "status": "healthy" if model_exists else "degraded",
        "timestamp": datetime.now().isoformat(),
        "model": "OK" if model_exists else "MISSING"
    }


@app.post("/api/predict", response_model=PredictionResponse)
async def api_predict(
    request: PredictionRequest,
    pipeline: PredictPipeline = Depends(get_pipeline)
):
    try:
        start = time.time()
        data = CustomData(
            op_setting_1=request.op_setting_1,
            op_setting_2=request.op_setting_2,
            op_setting_3=request.op_setting_3,
            sensor_2=request.sensor_2,
            sensor_3=request.sensor_3,
            sensor_4=request.sensor_4,
            sensor_7=request.sensor_7,
            sensor_8=request.sensor_8,
            sensor_9=request.sensor_9,
            sensor_11=request.sensor_11,
            sensor_12=request.sensor_12,
            sensor_13=request.sensor_13,
            sensor_14=request.sensor_14,
            sensor_15=request.sensor_15,
            sensor_17=request.sensor_17,
            sensor_20=request.sensor_20,
            sensor_21=request.sensor_21
        )

        pred_df = data.get_data_as_data_frame()
        preds, _ = pipeline.predict(pred_df)
        rul = round(float(preds[0]), 1)
        PREDICTION_COUNTER.inc()
        PREDICTION_LATENCY.observe(time.time() - start)
        PREDICTED_RUL.set(rul)

        if rul <= 20:
            status = "CRITICAL"
        elif rul <= 50:
            status = "WARNING"
        else:
            status = "HEALTHY"

        return PredictionResponse(
            predicted_rul=rul,
            status=status,
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        logging.error(f"API prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/monitor/drift")
async def check_drift(payload: dict):
    """Check for data drift in incoming sensor readings"""
    try:
        import pandas as pd
        from src.monitoring.drift_detector import DriftDetector

        reference_df = pd.read_csv("artifacts/train.csv")
        detector = DriftDetector(reference_df)

        current_df = pd.DataFrame(payload["data"])
        result = detector.check_drift(current_df)

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print("Starting Turbofan RUL Prediction API")
    print(f"Access at: http://localhost:{port}")
    print(f"API Docs at: http://localhost:{port}/docs")
    uvicorn.run(app, host="0.0.0.0", port=port)