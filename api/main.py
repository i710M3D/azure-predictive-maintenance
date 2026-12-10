"""FastAPI service: 24h component failure prediction.

The production model is loaded from the MLflow registry at startup
(``models:/pdm-lightgbm@production``). Features are computed with the same
``pdm.features.build_features`` code used for training.

Run locally:  uvicorn api.main:app --reload
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
)
from pdm.config import MODEL_ALIAS, REGISTERED_MODEL
from pdm.predict import Predictor, features_for_request

logger = logging.getLogger("pdm.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

LOAD_RETRIES = int(os.environ.get("MODEL_LOAD_RETRIES", "10"))
LOAD_RETRY_DELAY_S = float(os.environ.get("MODEL_LOAD_RETRY_DELAY_S", "3"))


def load_predictor() -> Predictor | None:
    """Load the production model, retrying while the MLflow server starts up."""
    for attempt in range(1, LOAD_RETRIES + 1):
        try:
            predictor = Predictor.from_registry()
            logger.info("Loaded %s v%s (alias '%s')", REGISTERED_MODEL, predictor.version, MODEL_ALIAS)
            return predictor
        except Exception as exc:  # noqa: BLE001 - any failure means "no model yet"
            logger.warning("Model load attempt %d/%d failed: %s", attempt, LOAD_RETRIES, exc)
            if attempt < LOAD_RETRIES:
                time.sleep(LOAD_RETRY_DELAY_S)
    logger.error("Could not load the model; /predict will return 503 until restart")
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tests inject a predictor beforehand; only hit the registry when none is set.
    if getattr(app.state, "predictor", None) is None:
        app.state.predictor = load_predictor()
    yield


app = FastAPI(
    title="Predictive maintenance API",
    description="Predicts which component of a machine will fail in the next 24 hours.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_predictor(request: Request) -> Predictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predictor


def to_frames(req: PredictRequest) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    telemetry = pd.DataFrame([r.model_dump() for r in req.telemetry])
    errors = pd.DataFrame(
        [e.model_dump() for e in req.errors], columns=["datetime", "errorID"]
    ).astype({"datetime": "datetime64[ns]", "errorID": str})
    telemetry["datetime"] = pd.to_datetime(telemetry["datetime"])
    last_repl = {c: pd.Timestamp(t) for c, t in req.last_replacement.model_dump().items()}
    return telemetry, errors, last_repl


def predict_many(reqs: list[PredictRequest], predictor: Predictor) -> list[PredictResponse]:
    rows = []
    for req in reqs:
        telemetry, errors, last_repl = to_frames(req)
        try:
            rows.append(features_for_request(req.machineID, req.model, req.age, telemetry, errors, last_repl))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"machine {req.machineID}: {exc}") from exc
    results = predictor.predict(pd.concat(rows, ignore_index=True))
    return [
        PredictResponse(
            machineID=req.machineID,
            prediction_time=req.prediction_time,
            alert_threshold=predictor.alert_threshold,
            model_version=predictor.version,
            **res,
        )
        for req, res in zip(reqs, results)
    ]


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor = getattr(request.app.state, "predictor", None)
    return HealthResponse(
        status="ok" if predictor else "degraded",
        model_loaded=predictor is not None,
        model_version=predictor.version if predictor else None,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    return predict_many([req], get_predictor(request))[0]


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    return BatchPredictResponse(predictions=predict_many(req.machines, get_predictor(request)))


@app.get("/model/info", response_model=ModelInfo)
def model_info(request: Request) -> ModelInfo:
    predictor = get_predictor(request)
    test_metrics: dict[str, float] = {}
    if predictor.run_id:
        from mlflow.tracking import MlflowClient

        metrics = MlflowClient().get_run(predictor.run_id).data.metrics
        test_metrics = {k.removeprefix("test_"): v for k, v in sorted(metrics.items()) if k.startswith("test_")}
    return ModelInfo(
        name=REGISTERED_MODEL,
        alias=MODEL_ALIAS,
        version=predictor.version,
        run_id=predictor.run_id,
        alert_threshold=predictor.alert_threshold,
        test_metrics=test_metrics,
    )
