"""MCP server exposing the predictive-maintenance model to AI assistants.

Run with stdio transport (what Claude Desktop, Cursor and MCP Inspector use):

    python -m mcp_server.server

The tools are thin wrappers around ``PdmService``; this file only adds:
- the tool descriptions the assistant reads to choose a tool,
- logging of every call to logs/mcp_tool_calls.log (one JSON line per call),
- error handling: bad input -> short message, unexpected error -> short message + traceback in the log.

All tools are read-only.
"""

import functools
import inspect
import json
import logging
import os
import time
from pathlib import Path
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

from mcp_server.schemas import (
    AtRiskResponse,
    ExplanationResponse,
    HistoryResponse,
    PredictionResponse,
    TelemetrySummaryResponse,
)
from mcp_server.service import PdmService, ToolInputError
from pdm.config import ROOT_DIR

# MLflow prints download progress bars; keep the client output clean.
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

# --- Logging -------------------------------------------------------------------------
# stdout carries the MCP protocol, so logs go to a file only.

LOG_PATH = Path(os.environ.get("PDM_MCP_LOG", ROOT_DIR / "logs" / "mcp_tool_calls.log"))
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("pdm.mcp")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)


def logged_tool(fn):
    """Log name, arguments, duration and outcome of every call, and turn errors into clean messages."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        record = {"tool": fn.__name__, "arguments": kwargs}

        def log(status: str, level=logging.INFO, **extra):
            record.update(status=status, duration_ms=round(1000 * (time.perf_counter() - start), 1), **extra)
            logger.log(level, json.dumps(record, default=str), exc_info=extra.pop("exc_info", None))

        try:
            result = fn(*args, **kwargs)
        except ToolInputError as exc:
            log("error", logging.WARNING, error=str(exc))
            raise ToolError(str(exc)) from None
        except Exception as exc:  # noqa: BLE001 - never leak a stack trace to the client
            logger.exception("Unexpected error in %s", fn.__name__)
            log("error", logging.ERROR, error=f"{type(exc).__name__}: {exc}")
            raise ToolError(f"Internal error while running {fn.__name__}. Details are in the server log.") from None
        log("ok")
        return result

    # Clean indentation so the description the LLM reads is tidy.
    wrapper.__doc__ = inspect.cleandoc(fn.__doc__ or "")
    return wrapper


# --- Server ----------------------------------------------------------------------------

mcp = FastMCP(
    "predictive-maintenance",
    instructions=(
        "Predictive maintenance for a fleet of 100 machines (machine IDs 1-100). A LightGBM model predicts "
        "which component (comp1-comp4) will fail in the next 24 hours from sensor data, error logs and "
        "maintenance history. The data is historical (2015), so 'now' means the last data time "
        "(2016-01-01 06:00) unless a timestamp is given. All tools are read-only."
    ),
)
service = PdmService()

MachineId = Annotated[int, Field(description="Machine ID, an integer from 1 to 100.")]
Timestamp = Annotated[
    str | None,
    Field(description="Optional time to look from, ISO format such as '2015-11-20 06:00', between "
                      "2015-01-01 05:00 and 2016-01-01 06:00. Leave empty for the latest data."),
]


@mcp.tool()
@logged_tool
def list_machines_at_risk(
    horizon_hours: Annotated[int, Field(description="Prediction horizon in hours. Only 24 is supported.")] = 24,
    top_k: Annotated[int, Field(description="Maximum number of machines to return, 1 to 100.")] = 10,
    min_probability: Annotated[float, Field(description="Only return machines whose failure probability is "
                                                        "at least this value, 0.0 to 1.0.")] = 0.5,
    timestamp: Timestamp = None,
) -> AtRiskResponse:
    """List the machines most likely to have a component failure in the next 24 hours.

    Use this for fleet-wide questions such as "which machines are at risk?" or "what needs
    attention today?". Scores all 100 machines and returns those with a failure probability of
    at least min_probability, highest first, with the component most likely to fail and whether
    the model raises an alert. An empty list means no machine is above min_probability.
    """
    return service.list_machines_at_risk(horizon_hours, top_k, min_probability, timestamp)


@mcp.tool()
@logged_tool
def predict_machine(machine_id: MachineId, timestamp: Timestamp = None) -> PredictionResponse:
    """Predict the failure probability of each component of ONE machine for the next 24 hours.

    Use this when the question is about a specific machine ("is machine 42 going to fail?").
    Returns the probability of each class (none, comp1, comp2, comp3, comp4), the predicted
    class, the overall failure probability and whether an alert is raised. To know WHY, call
    explain_prediction instead.
    """
    return service.predict_machine(machine_id, timestamp)


@mcp.tool()
@logged_tool
def explain_prediction(machine_id: MachineId, timestamp: Timestamp = None) -> ExplanationResponse:
    """Explain why the model flags (or does not flag) ONE machine, in plain language.

    Use this for "why is machine 42 flagged?" or "what is driving the risk?". Returns a one-line
    summary and the top 5 factors (SHAP contributions) pushing the prediction towards the most
    likely failing component, e.g. recent error counts, sensor averages compared with the fleet,
    or days since a component was replaced.
    """
    return service.explain_prediction(machine_id, timestamp)


@mcp.tool()
@logged_tool
def get_machine_history(
    machine_id: MachineId,
    days: Annotated[int, Field(description="How many days back to look, 1 to 365.")] = 30,
    timestamp: Timestamp = None,
) -> HistoryResponse:
    """Get the recent event history of ONE machine: errors, failures and maintenance.

    Use this for "show the maintenance history of machine 17" or "has machine 17 failed before?".
    Returns event counts, the date each component was last replaced, and the list of events
    (newest first) in the last `days` days. Maintenance events say whether the replacement was
    scheduled or done after a failure. No prediction is made.
    """
    return service.get_machine_history(machine_id, days, timestamp)


@mcp.tool()
@logged_tool
def get_telemetry_summary(
    machine_id: MachineId,
    days: Annotated[int, Field(description="How many days of hourly readings to summarise, 1 to 90.")] = 7,
    timestamp: Timestamp = None,
) -> TelemetrySummaryResponse:
    """Summarise the sensor readings of ONE machine: voltage, rotation, pressure and vibration.

    Use this for questions about sensor behaviour ("is machine 17 vibrating more than usual?").
    For each sensor returns mean, std, min, max and last value over the last `days` days, the
    fleet-wide mean and the percentage difference from it. No prediction is made.
    """
    return service.get_telemetry_summary(machine_id, days, timestamp)


@mcp.resource("pdm://model-card", name="model_card", mime_type="text/markdown")
def model_card() -> str:
    """Model card: registered version, training date, features, test metrics and limitations."""
    return service.model_card()


@mcp.resource("pdm://dataset", name="dataset", mime_type="text/markdown")
def dataset() -> str:
    """Description of the Azure Predictive Maintenance dataset: tables, sizes and date range."""
    return service.dataset_description()


def main() -> None:
    # Load data and model BEFORE starting the stdio transport. Besides making the first
    # answer fast, this matters on Windows: once the transport has a thread blocked reading
    # stdin, libraries that start a subprocess while loading (e.g. `platform` checks) can
    # hang on the shared stdin handle.
    service.warm_up()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
