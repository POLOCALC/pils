"""The SO forecast's results as JSON (pils.weather.forecast): times in UTC, the flyable periods.

The forecast itself downloads (Open-Meteo, ESO): here its results are made up, in its columns."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pils.weather import forecast as fc
from pils.weather import so_pwv_forecast as f


def test_site_times_become_utc_across_chiles_summer_time():
    # Chile is UTC-3 in December (summer time), UTC-4 in July
    times = pd.Series(pd.to_datetime(["2026-12-10 12:00", "2026-07-10 12:00"]))
    assert fc._utc(f, times) == ["2026-12-10T15:00:00Z", "2026-07-10T16:00:00Z"]


def test_values_are_json():
    assert fc._value(np.float64(1.23456)) == 1.235
    assert fc._value(np.nan) is None and fc._value(np.inf) is None
    assert fc._value(np.bool_(True)) is True and fc._value("HIGH") == "HIGH"


def test_flyable_periods():
    t = [f"2026-12-10T{h:02d}:00:00Z" for h in range(8)]
    ok = [False, True, True, None, True, True, True, False]
    assert fc._periods(ok, t) == [
        {"start": t[1], "last": t[2], "hours": 2},
        {"start": t[4], "last": t[6], "hours": 3},
    ]
    assert fc._periods([True, True], t[:2]) == [
        {"start": t[0], "last": t[1], "hours": 2}
    ]


def _frames():
    dt = pd.date_range("2026-12-10 00:00", periods=6, freq="h")  # site time
    med = np.array([1.0, 1.5, np.nan, 2.0, 2.5, 3.0])
    pwv = pd.DataFrame(
        {
            "dt": dt,
            "Combined_med": med,
            "Combined_lo1": med * 0.8,
            "Combined_hi1": med * 1.2,
            "Combined_lo2": med * 0.6,
            "Combined_hi2": med * 1.5,
            "Combined_sigma": 0.2,
            "confidence": ["HIGH"] * 6,
            "pwv_so_shifted": [1.1, 1.4, np.nan, np.nan, np.nan, np.nan],
            "GFS_med": med,
            "ECMWF_med": med,
            **{f"P_lt_{x:g}mm": 50.0 for x in f.THRESHOLDS_MM},
        }
    )
    wind = pd.DataFrame(
        {
            "dt": dt,
            "ws10": 5.0,
            "ws_layer_max": [10, 25, 25, 10, 10, 10],
            "gust_layer_max": 15.0,
            "flyable": [True, False, False, True, True, True],
            "flyable_84": [True, False, False, True, True, False],
        }
    )
    return pwv, wind


def test_the_result_holds_the_forecast_in_utc(tmp_path):
    pwv, wind = _frames()
    (tmp_path / "so_reports").mkdir()
    (tmp_path / "so_reports" / "so_flight_report_x.pdf").write_bytes(b"%PDF")
    (tmp_path / "so_pwv_forecast.png").write_bytes(b"png")
    r = fc._result(
        f,
        pwv,
        {"flags": {"corr": "mos", "nowcast": False}},
        wind,
        pd.Timestamp("2026-12-10T15:00Z").to_pydatetime(),
        tmp_path,
        "log",
    )
    json.dumps(r, allow_nan=False)  # JSON without NaN
    assert r["models"] == ["GFS", "ECMWF"] and r["improvements"] == {
        "corr": "mos",
        "nowcast": False,
    }
    first = r["pwv"][0]
    assert (
        first["t"] == "2026-12-10T03:00:00Z"
        and first["med"] == 1.0
        and first["measured"] == 1.1
    )
    assert (
        first["model:GFS"] == 1.0
        and first["p_lt_2"] == 50.0
        and first["confidence"] == "HIGH"
    )
    assert r["pwv"][2]["med"] is None  # an hour without a forecast stays, empty
    w = r["wind"]
    assert (
        w["unit"] == f.WIND_UNITS[f.WIND_UNIT][1]
        and w["flyable_by"] == "84 %-confident"
    )
    assert w["periods"] == [
        {"start": "2026-12-10T03:00:00Z", "last": "2026-12-10T03:00:00Z", "hours": 1},
        {"start": "2026-12-10T06:00:00Z", "last": "2026-12-10T07:00:00Z", "hours": 2},
    ]
    assert w["hours"][1]["ws_max"] == 25 and w["hours"][1]["flyable"] is False
    assert r["files"] == ["so_pwv_forecast.png", "so_reports/so_flight_report_x.pdf"]


def test_no_forecast_is_an_error_and_exit_code(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(f, "run", lambda: (None, None))
    with pytest.raises(RuntimeError, match="No forecast"):
        fc.run_forecast(tmp_path / "out", tmp_path / "cache")
    assert fc.main(["--out", str(tmp_path / "out")]) == 1
    assert "pils weather: No forecast" in capsys.readouterr().err
    assert not (tmp_path / "out" / fc.RESULT).exists()


def test_a_run_writes_forecast_json_in_its_folder(monkeypatch, tmp_path):
    pwv, wind = _frames()

    def run():
        f.RESULTS["wind"] = wind
        open("so_pwv_forecast.png", "wb").write(
            b"png"
        )  # the script writes in the current folder
        print("[TIME] all: 1 s")
        return pwv, {"flags": {}}

    monkeypatch.setattr(f, "run", run)
    here = __import__("os").getcwd()
    r = fc.run_forecast(tmp_path / "out", tmp_path / "cache")
    assert __import__("os").getcwd() == here  # back where it was
    assert f.CACHE_DIR == str((tmp_path / "cache").resolve())
    saved = json.loads((tmp_path / "out" / "forecast.json").read_text())
    assert (
        saved["pwv"] == r["pwv"]
        and saved["files"] == ["so_pwv_forecast.png"]
        and "[TIME] all" in saved["log"]
    )
