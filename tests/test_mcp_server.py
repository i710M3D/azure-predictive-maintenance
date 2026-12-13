"""Tests for the MCP server.

A tiny hand-made dataset (3 machines, 10 days) and a small LightGBM model trained on random
data are injected, so the tests need neither the real CSV files nor an MLflow server.
Tools are called through FastMCP, like a real client would, to also cover error handling
and logging.
"""

import asyncio
import json

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server import server
from mcp_server.service import PdmService, describe_feature
from pdm.config import CLASSES, SENSORS
from pdm.data import PdMData
from pdm.features import FEATURE_COLUMNS
from pdm.predict import Predictor

T0 = pd.Timestamp("2015-10-01 00:00")
END = T0 + pd.Timedelta(hours=10 * 24 - 1)  # last telemetry time: 2015-10-10 23:00


def tiny_data() -> PdMData:
    times = pd.date_range(T0, END, freq="h")
    rng = np.random.default_rng(0)
    telemetry = pd.DataFrame({
        "datetime": np.tile(times, 3),
        "machineID": np.repeat([1, 2, 3], len(times)).astype("int64"),
        **{s: rng.normal(loc, 1, 3 * len(times)) for s, loc in zip(SENSORS, (170, 450, 100, 40))},
    })
    errors = pd.DataFrame({
        "datetime": [T0 + pd.Timedelta(days=d) for d in (2, 8, 9)],
        "machineID": [1, 1, 2],
        "errorID": ["error1", "error2", "error5"],
    })
    failures = pd.DataFrame({"datetime": [T0 + pd.Timedelta(days=5)], "machineID": [1], "failure": ["comp2"]})
    maint = pd.DataFrame({
        "datetime": [T0 - pd.Timedelta(days=40), T0 + pd.Timedelta(days=5), T0 + pd.Timedelta(days=7)],
        "machineID": [1, 1, 1],
        "comp": ["comp1", "comp2", "comp4"],  # comp2 replaced at the failure time -> "after failure"
    })
    machines = pd.DataFrame({"machineID": [1, 2, 3], "model": ["model1", "model3", "model4"], "age": [5, 10, 15]})
    return PdMData(telemetry, errors, maint, machines, failures)


@pytest.fixture(scope="module")
def service():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    model = LGBMClassifier(n_estimators=10, verbose=-1).fit(X, rng.integers(0, len(CLASSES), size=500))
    return PdmService(data=tiny_data(), predictor=Predictor(model=model, alert_threshold=0.5, version="test"))


@pytest.fixture(autouse=True)
def use_test_service(service, monkeypatch):
    monkeypatch.setattr(server, "service", service)


def call(tool: str, **args) -> dict:
    """Call a tool through FastMCP and parse its JSON result."""
    content = asyncio.run(server.mcp.call_tool(tool, args))
    return json.loads(content[0].text)


def call_error(tool: str, **args) -> str:
    with pytest.raises(ToolError) as exc:
        asyncio.run(server.mcp.call_tool(tool, args))
    message = str(exc.value)
    assert "Traceback" not in message
    return message


# --- Server wiring ---------------------------------------------------------------------

def test_all_tools_are_registered_with_descriptions():
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    assert set(tools) == {"list_machines_at_risk", "predict_machine", "explain_prediction",
                          "get_machine_history", "get_telemetry_summary"}
    for tool in tools.values():
        assert len(tool.description) > 100
        for name, prop in tool.inputSchema["properties"].items():
            assert prop.get("description"), f"{tool.name}.{name} has no description"


def test_resources():
    uris = {str(r.uri) for r in asyncio.run(server.mcp.list_resources())}
    assert uris == {"pdm://model-card", "pdm://dataset"}
    card = list(asyncio.run(server.mcp.read_resource("pdm://model-card")))[0].content
    assert "Registered version: test" in card and "days_since_comp1" in card
    dataset = list(asyncio.run(server.mcp.read_resource("pdm://dataset")))[0].content
    assert "| telemetry | 720 | 3 |" in dataset


# --- list_machines_at_risk --------------------------------------------------------------

def test_list_machines_at_risk_ranks_machines():
    out = call("list_machines_at_risk", min_probability=0.0, top_k=2)
    assert out["machines_scored"] == 3
    assert out["machines_above_min_probability"] == 3
    probs = [m["failure_probability"] for m in out["machines"]]
    assert len(probs) == 2 and probs == sorted(probs, reverse=True)
    assert out["as_of"].startswith("2015-10-10T23:00")  # defaults to the latest data time


def test_list_machines_at_risk_can_be_empty():
    out = call("list_machines_at_risk", min_probability=1.0)
    assert out["machines"] == [] or all(m["failure_probability"] == 1.0 for m in out["machines"])


@pytest.mark.parametrize("args, expected", [
    ({"horizon_hours": 48}, "only predicts failures in the next 24 hours"),
    ({"top_k": 0}, "top_k must be between 1 and 100"),
    ({"min_probability": 1.5}, "min_probability must be between 0.0 and 1.0"),
    ({"timestamp": "yesterday-ish"}, "Invalid timestamp"),
    ({"timestamp": "2014-06-01"}, "outside the available data"),
])
def test_list_machines_at_risk_rejects_bad_input(args, expected):
    assert expected in call_error("list_machines_at_risk", **args)


# --- predict_machine --------------------------------------------------------------------

def test_predict_machine():
    out = call("predict_machine", machine_id=2, timestamp="2015-10-05 14:30")
    assert out["as_of"].startswith("2015-10-05T14:00")  # rounded down to the hour
    assert set(out["probabilities"]) == set(CLASSES)
    assert sum(out["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert out["alert"] == (out["failure_probability"] >= 0.5)
    assert out["most_likely_component"] in CLASSES[1:]


def test_predict_machine_unknown_id():
    assert "Unknown machine_id 999. Valid machine IDs are 1 to 3." in call_error("predict_machine", machine_id=999)


def test_predict_machine_needs_24h_of_history():
    # The first 23 hours do not have a full 24h window yet.
    assert "outside the available data" in call_error("predict_machine", machine_id=1, timestamp="2015-10-01 10:00")
    call("predict_machine", machine_id=1, timestamp="2015-10-01 23:00")  # first valid time


def test_predict_machine_rejects_time_zones():
    assert "without a time zone" in call_error("predict_machine", machine_id=1, timestamp="2015-10-05T00:00+02:00")


# --- explain_prediction -----------------------------------------------------------------

def test_explain_prediction():
    out = call("explain_prediction", machine_id=1)
    assert out["summary"].startswith("Machine 1 is")
    assert len(out["reasons"]) == 5
    for reason in out["reasons"]:
        assert f"risk of a {out['explained_component']} failure" in reason["text"]
        assert ("raises" in reason["text"]) == (reason["contribution"] > 0)


def test_explain_prediction_unknown_id():
    assert "Unknown machine_id" in call_error("explain_prediction", machine_id=0)


def test_describe_feature():
    fleet = pd.Series({"volt": 170.0, "rotate": 450.0, "pressure": 100.0, "vibration": 40.0})
    assert describe_feature("rotate_mean_24h", 370.5, fleet) == \
        "average rotation over the last 24h is 370.5 (fleet average 450.0)"
    assert describe_feature("error2_count_24h", 2.0, fleet) == "2 error2 error(s) logged in the last 24h"
    assert describe_feature("days_since_comp3", 12.25, fleet) == "12.2 days since comp3 was last replaced"
    assert describe_feature("model_model3", 0.0, fleet) == "machine is not a model3"


# --- get_machine_history ----------------------------------------------------------------

def test_get_machine_history():
    out = call("get_machine_history", machine_id=1, days=30)
    assert out["counts"] == {"errors": 2, "failures": 1, "maintenance": 2}
    times = [e["datetime"] for e in out["events"]]
    assert times == sorted(times, reverse=True)
    details = [e["detail"] for e in out["events"] if e["type"] == "maintenance"]
    assert "comp2 replaced (after failure)" in details and "comp4 replaced (scheduled)" in details
    # comp1 was replaced 40 days before the data starts: outside the window, still reported as last replacement
    assert out["last_replacement"]["comp1"].startswith("2015-08-22")
    assert out["last_replacement"]["comp3"] is None


def test_get_machine_history_window_and_machine_without_events():
    # machine 1 has errors on days 2 and 8; only the day-8 one is in the last 2 days
    assert call("get_machine_history", machine_id=1, days=2)["counts"]["errors"] == 1
    assert call("get_machine_history", machine_id=3)["events"] == []


@pytest.mark.parametrize("args, expected", [
    ({"machine_id": 101}, "Unknown machine_id"),
    ({"machine_id": 1, "days": 0}, "days must be between 1 and 365"),
    ({"machine_id": 1, "days": 1000}, "days must be between 1 and 365"),
])
def test_get_machine_history_rejects_bad_input(args, expected):
    assert expected in call_error("get_machine_history", **args)


# --- get_telemetry_summary --------------------------------------------------------------

def test_get_telemetry_summary(service):
    out = call("get_telemetry_summary", machine_id=2, days=3)
    assert out["n_readings"] == 72
    assert [s["sensor"] for s in out["sensors"]] == SENSORS
    volt = out["sensors"][0]
    assert volt["min"] <= volt["mean"] <= volt["max"]
    expected = 100 * (volt["mean"] - volt["fleet_mean"]) / volt["fleet_mean"]
    assert volt["diff_from_fleet_pct"] == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize("args, expected", [
    ({"machine_id": -1}, "Unknown machine_id"),
    ({"machine_id": 1, "days": 91}, "days must be between 1 and 90"),
    ({"machine_id": 1, "timestamp": "2016-02-01"}, "outside the available data"),
])
def test_get_telemetry_summary_rejects_bad_input(args, expected):
    assert expected in call_error("get_telemetry_summary", **args)


# --- Cross-cutting ---------------------------------------------------------------------

def test_tool_calls_are_logged():
    call("get_telemetry_summary", machine_id=3, days=1)
    call_error("predict_machine", machine_id=12345)
    lines = server.LOG_PATH.read_text(encoding="utf-8").strip().splitlines()[-2:]
    ok, err = (json.loads(line.split(" ", 3)[3]) for line in lines)
    assert ok["tool"] == "get_telemetry_summary" and ok["status"] == "ok" and "duration_ms" in ok
    assert ok["arguments"]["machine_id"] == 3
    assert err["tool"] == "predict_machine" and err["status"] == "error" and "12345" in err["error"]


def test_unexpected_errors_do_not_leak_details(monkeypatch, service):
    def boom(*args, **kwargs):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(service, "get_telemetry_summary", boom)
    message = call_error("get_telemetry_summary", machine_id=1)
    assert "Internal error" in message and "secret" not in message


def test_tools_do_not_modify_data(service):
    before = {name: getattr(service.data, name).copy() for name in ("telemetry", "errors", "maint", "machines", "failures")}
    call("list_machines_at_risk", min_probability=0.0)
    call("explain_prediction", machine_id=1)
    call("get_machine_history", machine_id=1)
    call("get_telemetry_summary", machine_id=1)
    for name, df in before.items():
        pd.testing.assert_frame_equal(getattr(service.data, name), df)


def test_fleet_features_match_the_single_machine_path(service):
    """The fast fleet path must give exactly the API's per-machine features."""
    at = pd.Timestamp("2015-10-09 05:00")
    fleet = service.fleet_features(at)
    single = pd.concat([service.feature_row(m, at) for m in (1, 2, 3)], ignore_index=True)
    pd.testing.assert_frame_equal(fleet, single)
