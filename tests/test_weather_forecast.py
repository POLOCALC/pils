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
            "t_0": -3.0,
            "ws10_lo2": 1.0,
            "ws10_hi2": 9.0,
            "gust_layer_max_med": 14.0,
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
    # The free air and the ensemble's spread, for a day's distributions
    h = w["hours"][0]
    assert (h["t_0m"], h["ws10_lo2"], h["ws10_hi2"], h["gust_max_med"]) == (
        -3,
        1,
        9,
        14,
    )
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


# -- a past window: the models against the measurements --------------------------------


def _at(monkeypatch, when):
    """The site's clock at ``when`` (site time)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    t = datetime.fromisoformat(when).replace(tzinfo=ZoneInfo(f.TZ))
    monkeypatch.setattr(fc, "_site_today", lambda _f: t)


def test_a_window_is_checked(monkeypatch):
    _at(monkeypatch, "2026-12-10T21:00")
    assert fc._window(f, None, None) == (None, False)
    # ending before today: the past against the measurements
    assert fc._window(f, "2025-11-27", "2025-12-13") == (
        ("2025-11-27", "2025-12-13"),
        True,
    )
    # ending today or later: a forecast over those days
    assert fc._window(f, "2026-12-12", "2026-12-20") == (
        ("2026-12-12", "2026-12-20"),
        False,
    )
    assert fc._window(f, "2026-12-08", "2026-12-25") == (
        ("2026-12-08", "2026-12-25"),
        False,
    )
    for start, end, said in [
        ("2025-11-27", None, "both"),
        ("27/11/2025", "2025-12-13", "YYYY-MM-DD"),
        ("2025-12-13", "2025-11-27", "after it ends"),
        ("2026-12-12", "2026-12-26", "15 days ahead: the window ends by 2026-12-25"),
        ("2026-09-01", "2026-12-12", "60 days back at most"),
    ]:
        with pytest.raises(ValueError, match=said):
            fc._window(f, start, end)


def test_the_detailed_day_is_the_next_flight_day(monkeypatch):
    _at(monkeypatch, "2026-12-10T09:00")  # today's flight hours (08-17) still to come
    assert fc._report_day(f, None, False, None) == "2026-12-10"
    _at(monkeypatch, "2026-12-10T17:30")  # over: tomorrow
    assert fc._report_day(f, None, False, None) == "2026-12-11"
    # in a window: its first day if later, its last if earlier
    assert fc._report_day(f, ("2026-12-14", "2026-12-20"), False, None) == "2026-12-14"
    assert (
        fc._report_day(f, ("2026-12-14", "2026-12-20"), False, "2026-12-16")
        == "2026-12-16"
    )
    with pytest.raises(ValueError, match="outside the window"):
        fc._report_day(f, ("2026-12-14", "2026-12-20"), False, "2026-12-21")
    with pytest.raises(ValueError, match="before today"):
        fc._report_day(f, None, False, "2026-12-09")
    with pytest.raises(ValueError, match="not for a past window"):
        fc._report_day(f, ("2025-11-27", "2025-12-13"), True, "2025-11-28")
    assert fc._report_day(f, ("2025-11-27", "2025-12-13"), True, None) is None


def test_the_detailed_days_files(tmp_path):
    reports = tmp_path / "so_reports"
    reports.mkdir()
    for name in (
        "report_pwv_2026-12-11.png",
        "so_flight_report_2026-12-11.pdf",
        "report_pwv_2026-12-12.png",
    ):
        (reports / name).write_bytes(b"x")
    assert fc._report(tmp_path, "2026-12-11") == {
        "day": "2026-12-11",
        "files": {
            "pwv": "so_reports/report_pwv_2026-12-11.png",
            "pdf": "so_reports/so_flight_report_2026-12-11.pdf",
        },
    }
    assert (
        fc._report(tmp_path, "2026-12-13") is None
        and fc._report(tmp_path, None) is None
    )


def test_a_forecast_window_runs_on_the_cache_with_its_day(monkeypatch, tmp_path):
    from pathlib import Path

    _at(monkeypatch, "2026-12-10T21:00")
    pwv, wind = _frames()
    seen = {}

    def run():
        seen.update(
            window=(f.START_DATE, f.END_DATE),
            day=f.REPORT_DATE,
            cache=f.CACHE_DIR,
            url=f.FORECAST_URL,
        )
        f.RESULTS["wind"] = wind
        Path("so_reports").mkdir()
        Path("so_reports/report_wind_2026-12-14.png").write_bytes(b"png")
        return pwv, {"flags": {}}

    url, report_date = f.FORECAST_URL, f.REPORT_DATE
    monkeypatch.setattr(f, "run", run)
    r = fc.run_forecast(
        tmp_path / "out", tmp_path / "cache", "2026-12-12", "2026-12-20", "2026-12-14"
    )
    assert seen == {
        "window": ("2026-12-12", "2026-12-20"),
        "day": "2026-12-14",
        "cache": str((tmp_path / "cache").resolve()),  # the forecast's own downloads
        "url": url,  # the live models
    }
    assert r["window"] == {"start": "2026-12-12", "end": "2026-12-20", "past": False}
    assert r["report"] == {
        "day": "2026-12-14",
        "files": {"wind": "so_reports/report_wind_2026-12-14.png"},
    }
    assert "scores" not in r
    # put back: the next run follows today, its day the script's own
    assert f.START_DATE is None and f.END_DATE is None and f.REPORT_DATE == report_date


def test_scores_compare_each_model_with_the_measurements():
    dt = pd.date_range("2025-12-01 06:00", periods=6, freq="h")  # site time
    pwv = pd.DataFrame(
        {
            "dt": dt,
            "pwv_so_shifted": [1.0, 1.0, 3.0, np.nan, 1.0, 1.0],
            "Combined_med": [1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
            "GFS_med": [1.0, 1.0, 3.0, 2.0, 1.0, 1.0],
            "ECMWF_med": np.nan,
        }
    )
    s = fc._scores(f, pwv, ["GFS", "ECMWF"])
    json.dumps(s, allow_nan=False)
    c = s["Combined"]
    # 5 hours with both: +0.5 four times, -1.5 once
    assert c["hours"] == 5 and c["bias"] == pytest.approx(0.1)
    assert c["rms"] == pytest.approx(np.sqrt((4 * 0.25 + 2.25) / 5), abs=1e-3)
    assert c["median_abs"] == 0.5
    # flight hours 08-17: 08:00 (3.0 measured), 10:00, 11:00; under 2 mm: 2 of 3 agree
    assert c["flight_hours"] == 3 and c["same_side"]["2"] == pytest.approx(
        2 / 3, abs=1e-3
    )
    assert s["GFS"]["bias"] == 0 and s["GFS"]["same_side"]["2"] == 1
    assert s["ECMWF"] == {"hours": 0}  # no ECMWF then (before 2024)


def test_a_past_window_runs_on_the_archive_and_puts_the_settings_back(
    monkeypatch, tmp_path
):
    pwv, wind = _frames()
    before = {
        n: getattr(f, n)
        for n in (
            "FORECAST_URL",
            "CACHE_DIR",
            "USE_APEX_PAGE_RADIOMETER",
            "EXTERNAL_FORECASTS",
            "fetch_history",
        )
    }
    seen = {}

    def run():
        seen.update(
            url=f.FORECAST_URL,
            cache=f.CACHE_DIR,
            window=(f.START_DATE, f.END_DATE),
            history=f.fetch_history("gfs", {}),
            page=f.USE_APEX_PAGE_RADIOMETER,
            external=f.EXTERNAL_FORECASTS,
        )
        f.RESULTS["wind"] = wind
        return pwv, {"flags": {}}

    monkeypatch.setattr(f, "run", run)
    r = fc.run_forecast(
        tmp_path / "out", tmp_path / "cache", "2025-11-27", "2025-12-13"
    )
    assert seen["url"] == fc.HISTORICAL_URL and seen["window"] == (
        "2025-11-27",
        "2025-12-13",
    )
    assert seen["history"] is None and seen["page"] is False and seen["external"] == {}
    # its own downloads, not the forecast's cache (whose APEX stretch it would replace)
    assert seen["cache"] != str((tmp_path / "cache").resolve())
    assert not __import__("os").path.exists(seen["cache"])  # removed after
    after = {n: getattr(f, n) for n in before}
    assert after == before and f.START_DATE is None and f.END_DATE is None
    assert r["window"] == {"start": "2025-11-27", "end": "2025-12-13", "past": True}
    assert (
        set(r["scores"]) == {"Combined", "GFS", "ECMWF"}
        and r["scores"]["GFS"]["hours"] == 2
    )
    saved = json.loads((tmp_path / "out" / fc.RESULT).read_text())
    assert saved["scores"] == r["scores"]


def test_the_command_takes_a_past_window(monkeypatch, tmp_path, capsys):
    got = {}

    def run_forecast(out, cache, start, end, day):
        got.update(out=out, start=start, end=end, day=day)
        return {"pwv": [1, 2]}

    monkeypatch.setattr(fc, "run_forecast", run_forecast)
    assert (
        fc.main(
            ["--out", str(tmp_path), "--start", "2025-11-27", "--end", "2025-12-13"]
        )
        == 0
    )
    assert got == {
        "out": str(tmp_path),
        "start": "2025-11-27",
        "end": "2025-12-13",
        "day": None,
    }
    assert fc.main(["--out", str(tmp_path), "--day", "2026-12-11"]) == 0
    assert got["day"] == "2026-12-11"
    monkeypatch.undo()
    assert fc.main(["--out", str(tmp_path), "--start", "2025-11-27"]) == 1
    assert "both its start and its end" in capsys.readouterr().err
