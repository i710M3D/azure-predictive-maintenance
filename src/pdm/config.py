"""Central configuration: paths, dates, windows and seeds.

Every other module imports its constants from here so that the pipeline
can be changed in one place.
"""

from pathlib import Path

import pandas as pd

# --- Paths -------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DRIFT_DIR = REPORTS_DIR / "drift"

FEATURES_PATH = PROCESSED_DIR / "features.parquet"
LABELED_PATH = PROCESSED_DIR / "labeled.parquet"
SPLITS_DIR = PROCESSED_DIR / "splits"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CLASS_DIST_PATH = REPORTS_DIR / "class_distribution.csv"

# --- Dataset -----------------------------------------------------------------
KAGGLE_DATASET = "arnabbiswas1/microsoft-azure-predictive-maintenance"
RAW_FILES = {
    "telemetry": "PdM_telemetry.csv",
    "errors": "PdM_errors.csv",
    "maint": "PdM_maint.csv",
    "machines": "PdM_machines.csv",
    "failures": "PdM_failures.csv",
}
N_MACHINES = 100
SENSORS = ["volt", "rotate", "pressure", "vibration"]
ERROR_TYPES = ["error1", "error2", "error3", "error4", "error5"]
COMPONENTS = ["comp1", "comp2", "comp3", "comp4"]
MACHINE_MODELS = ["model1", "model2", "model3", "model4"]

# --- Feature engineering -----------------------------------------------------
SAMPLING_FREQ = "3h"           # one row per machine every 3 hours
SHORT_WINDOW_H = 3             # short rolling window (hours)
LONG_WINDOW_H = 24             # long rolling window (hours)
ERROR_WINDOW_H = 24            # error count window (hours)

# --- Labels ------------------------------------------------------------------
HORIZON_H = 24                 # predict failures in the next 24 hours
NO_FAILURE = "none"
CLASSES = [NO_FAILURE] + COMPONENTS

# --- Time-based split (inclusive starts, exclusive ends) ---------------------
TRAIN_START = pd.Timestamp("2015-01-01")
VAL_START = pd.Timestamp("2015-09-01")
TEST_START = pd.Timestamp("2015-10-01")
TEST_END = pd.Timestamp("2016-01-01")

# --- Modelling ---------------------------------------------------------------
RANDOM_SEED = 42
MLFLOW_EXPERIMENT = "pdm-failure-24h"
REGISTERED_MODEL = "pdm-lightgbm"
MODEL_ALIAS = "production"
# Runs are logged to an MLflow server that proxies artifacts (see `make mlflow`
# and docker-compose.yml), so the same registry works on the host and in Docker.
# Override with the MLFLOW_TRACKING_URI environment variable.
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_DIR = ROOT_DIR / "mlruns"          # sqlite backend store
MLFLOW_ARTIFACTS_DIR = ROOT_DIR / "mlartifacts"


def tracking_uri() -> str:
    import os

    return os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
