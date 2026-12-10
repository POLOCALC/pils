"""Run the SO PWV and wind forecast and keep what it found as JSON, beside its plots and report.

The forecast itself is :mod:`pils.weather.so_pwv_forecast`, kept as its author wrote it: a
script with its settings at the top, which writes its plots and its flight-day report in the
current folder and its downloads in ``CACHE_DIR``. :func:`run_forecast` runs it in a given
folder and writes ``forecast.json`` there: the hourly PWV forecast with its bands and the
measured PWV, the wind with the go/no-go, the flyable periods and the files written.

Times are UTC (ISO 8601, ``Z``); the script works in the site's local time
(``so_pwv_forecast.TZ``, Chile).

A past window (``start`` and ``end``, before today) compares the models with what APEX
measured, e.g. over a campaign: the models' values for those days come from Open-Meteo's
archive of past forecasts (:data:`HISTORICAL_URL`), uncorrected (the corrections are fitted
on the last weeks only), and ``forecast.json`` adds how far each was from the measurements
(``scores``). These are the models' same-day values, not what they forecast days before.
Open-Meteo has ECMWF's from 2024 on: the windows before have GFS alone.

    python -m pils.weather --out DIR [--cache DIR]
    python -m pils.weather --out DIR --start 2025-11-27 --end 2025-12-13
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FORMAT = 1  # of forecast.json: bumped when a reader would misread a newer one
RESULT = "forecast.json"
# Open-Meteo's archive of past forecasts: the live address serves the last 3 months only
HISTORICAL_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


class _Tee(io.TextIOBase):
    """Write to several streams: the log kept, and the console."""

    def __init__(self, *streams: Any):
        self.streams = streams

    def write(self, text: str) -> int:  # noqa: D102
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self) -> None:  # noqa: D102
        for s in self.streams:
            s.flush()


def run_forecast(
    out: Path | str,
    cache: Path | str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    """Run the forecast in ``out`` and write ``out/forecast.json``; return what it holds.

    Parameters
    ----------
    out : Path or str
        The folder for the plots, the report and ``forecast.json`` (made if missing).
    cache : Path or str, optional
        Where the downloads are kept between runs (the archived model runs, the APEX
        measurements): the first run downloads weeks of them, the next ones what is new.
        The script's own default (``SO_PWV_CACHE`` or ``~/so_pwv_cache``) without it.
        Not used for a past window, which downloads its days in a folder of its own: the
        script's cache keeps one stretch of APEX measurements, the last weeks', and an
        older window would replace it.
    start, end : str, optional
        A past window, ``YYYY-MM-DD`` at the site, both days included, ``end`` before
        today: the models against the measurements then (see the module's description).
        Without them, the forecast from 2 days ago to a week ahead.

    Returns
    -------
    dict
        What ``forecast.json`` holds.

    Raises
    ------
    ValueError
        When ``start``/``end`` are not a past window (one without the other, not dates,
        ``start`` after ``end``, ``end`` today or later).
    RuntimeError
        When there is no forecast (no model could be downloaded).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pils.weather import so_pwv_forecast as f

    past = _past_window(f, start, end)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if cache is not None and not past:
        f.CACHE_DIR = str(Path(cache).resolve())
    f.START_DATE, f.END_DATE = past or (None, None)  # None: the window follows today
    f._AUTO.clear()
    log = io.StringIO()
    here = os.getcwd()
    started = datetime.now(UTC)
    try:
        os.chdir(out)
        with (
            contextlib.redirect_stdout(_Tee(log, sys.stdout)),
            _past_settings(f, past is not None),
        ):
            pwv, system = f.run()
    finally:
        os.chdir(here)
        plt.close("all")
    window = (f.START_DATE, f.END_DATE)  # the days the script ran for
    if past:
        f.START_DATE = f.END_DATE = None
        f._AUTO.clear()
    if pwv is None or system is None or not len(pwv):
        raise RuntimeError("No forecast for the window:\n" + log.getvalue()[-2000:])
    result = _result(
        f, pwv, system, f.RESULTS.get("wind"), started, out, log.getvalue()
    )
    result["window"] = {"start": window[0], "end": window[1], "past": bool(past)}
    if past:
        result["models_from"] = "Open-Meteo's archive of past forecasts, uncorrected"
        result["scores"] = _scores(f, pwv, result["models"])
    tmp = out / (RESULT + ".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(out / RESULT)
    return result


def _past_window(f: Any, start: str | None, end: str | None) -> tuple[str, str] | None:
    """Check a past window: ``(start, end)`` as ``YYYY-MM-DD``, or None for the forecast."""
    if start is None and end is None:
        return None
    if start is None or end is None:
        raise ValueError("A past window needs both its start and its end")
    try:
        a, b = (datetime.strptime(d, "%Y-%m-%d").date() for d in (start, end))
    except ValueError as e:
        raise ValueError(f"Dates are YYYY-MM-DD: {e}") from None
    from zoneinfo import ZoneInfo

    today = datetime.now(ZoneInfo(f.TZ)).date()
    if a > b:
        raise ValueError(f"The window starts ({a}) after it ends ({b})")
    if b >= today:
        raise ValueError(f"A past window ends before today ({today}, at the site)")
    return a.isoformat(), b.isoformat()


@contextlib.contextmanager
def _past_settings(f: Any, past: bool) -> Any:
    """For a past window, the script's settings changed while it runs, and put back.

    The models from the archive of past forecasts; no corrections (the archived runs they
    are fitted on are the last weeks'); no live APEX page nor APEX's own forecast (today's);
    the downloads in a folder of their own, removed after.
    """
    if not past:
        yield
        return
    import tempfile

    names = (
        "FORECAST_URL",
        "CACHE_DIR",
        "USE_APEX_PAGE_RADIOMETER",
        "EXTERNAL_FORECASTS",
        "fetch_history",
    )
    saved = {n: getattr(f, n) for n in names}
    with tempfile.TemporaryDirectory(prefix="pils-weather-") as tmp:
        f.FORECAST_URL = HISTORICAL_URL
        f.CACHE_DIR = tmp
        f.USE_APEX_PAGE_RADIOMETER = False
        f.EXTERNAL_FORECASTS = {}
        f.fetch_history = lambda model, cfg: None
        try:
            yield
        finally:
            for n, v in saved.items():
                setattr(f, n, v)


def _scores(f: Any, pwv: Any, models: list[str]) -> dict[str, Any]:
    """How far each model, and their combination, was from the measured PWV.

    For each: the hours with both, the mean difference (model - measured, mm), its rms and
    the median of its size, and over the flight hours (site time) the share of those where
    the model and the measurement are on the same side of each threshold.
    """
    import numpy as np

    measured = pwv["pwv_so_shifted"] if "pwv_so_shifted" in pwv else None
    hour = pwv["dt"].dt.hour
    flying = (hour >= f.FLIGHT_HOURS[0]) & (hour <= f.FLIGHT_HOURS[1])
    out: dict[str, Any] = {}
    for name in ["Combined", *models]:
        col = f"{name}_med"
        if measured is None or col not in pwv:
            continue
        both = pwv[col].notna() & measured.notna()
        d = (pwv[col] - measured)[both].to_numpy(dtype=float)
        if not len(d):
            out[name] = {"hours": 0}
            continue
        fly = both & flying
        agree = {
            f"{x:g}": _num(((pwv[col] < x) == (measured < x))[fly].mean())
            if fly.any()
            else None
            for x in f.THRESHOLDS_MM
        }
        out[name] = {
            "hours": len(d),
            "bias": _num(d.mean()),
            "rms": _num(np.sqrt((d**2).mean())),
            "median_abs": _num(np.median(np.abs(d))),
            "flight_hours": int(fly.sum()),
            "same_side": agree,
        }
    return out


def _num(v: Any, digits: int = 3) -> float | None:
    """Return a finite number, rounded, or None (JSON has no NaN)."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return round(x, digits) if math.isfinite(x) else None


def _utc(f: Any, times: Any) -> list[str | None]:
    """Convert the script's local (naive) times to UTC ISO strings."""
    import pandas as pd

    idx = pd.DatetimeIndex(times).tz_localize(
        f.TZ, ambiguous="NaT", nonexistent="shift_forward"
    )
    return [
        None if pd.isna(t) else t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        for t in idx
    ]


def _value(v: Any) -> Any:
    """Return a cell as JSON: text, true/false, or a finite number (else None)."""
    import numpy as np

    if isinstance(v, str):
        return v
    if isinstance(v, bool | np.bool_):
        return bool(v)
    return _num(v)


def _rows(f: Any, df: Any, columns: dict[str, str]) -> list[dict[str, Any]]:
    """One dict an hour: ``t`` (UTC) and the ``columns`` there are, renamed."""
    have = {k: v for k, v in columns.items() if k in df}
    times = _utc(f, df["dt"])
    rows = []
    for i, t in enumerate(times):
        if t is None:
            continue
        row: dict[str, Any] = {"t": t}
        for src, name in have.items():
            row[name] = _value(df[src].iat[i])
        rows.append(row)
    return rows


def _result(
    f: Any, pwv: Any, system: Any, wind: Any, started: datetime, out: Path, log: str
) -> dict[str, Any]:
    """Gather what forecast.json holds (see the module's description)."""
    labels = [m["label"] for m in f.MODELS.values() if f"{m['label']}_med" in pwv]
    columns = {
        "Combined_med": "med",
        "Combined_lo1": "lo1",
        "Combined_hi1": "hi1",
        "Combined_lo2": "lo2",
        "Combined_hi2": "hi2",
        "Combined_sigma": "sigma",
        "confidence": "confidence",
        "pwv_so_shifted": "measured",
        **{f"P_lt_{x:g}mm": f"p_lt_{x:g}" for x in f.THRESHOLDS_MM},
        **{f"{lab}_med": f"model:{lab}" for lab in labels if lab != "Combined"},
        **{f"ext:{name}": f"external:{name}" for name in f.EXTERNAL_FORECASTS},
    }
    result: dict[str, Any] = {
        "format": FORMAT,
        "made": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "site": {
            "name": "Simons Observatory",
            "lat": f.LAT,
            "lon": f.LON,
            "altitude_m": f.Z_SO,
            "tz": f.TZ,
        },
        "measured": "site radiometer"
        if f.SITE_TRUTH_FILE
        else "APEX radiometer, scaled to 5,200 m",
        "models": [lab for lab in labels if lab != "Combined"],
        "improvements": {
            k: v
            for k, v in (system.get("flags") or {}).items()
            if isinstance(v, bool | str)
        },
        "thresholds_mm": list(f.THRESHOLDS_MM),
        "flight_hours": list(f.FLIGHT_HOURS),
        "pwv": _rows(f, pwv, columns),
        "wind": None,
        "files": [],
        "log": log[-20000:],
    }
    if wind is not None and len(wind):
        unit = f.WIND_UNITS[f.WIND_UNIT][1]
        wcols = {
            "ws10": "ws10",
            "gust10": "gust10",
            "wd10": "dir10",
            "ws_layer_max": "ws_max",
            "gust_layer_max": "gust_max",
            "ws_layer_max_hi1": "ws_max_hi1",
            "gust_layer_max_hi1": "gust_max_hi1",
            "apex_ws": "measured",
            "t2m": "t2m",
            "flyable": "flyable",
            "flyable_84": "flyable_84",
            **{f"ws_{h}": f"ws_{h}m" for h in f.WIND_HEIGHTS_AGL},
            **{f"gust_{h}": f"gust_{h}m" for h in f.WIND_HEIGHTS_AGL},
        }
        rows = _rows(f, wind, wcols)
        key = "flyable_84" if "flyable_84" in wind else "flyable"
        result["wind"] = {
            "unit": unit,
            "limit": f.WIND_LIMIT,
            "gust_limit": f.GUST_LIMIT,
            "heights_m": list(f.WIND_HEIGHTS_AGL),
            "flyable_by": "84 %-confident"
            if key == "flyable_84"
            else "median forecast",
            "periods": _periods([r.get(key) for r in rows], [r["t"] for r in rows]),
            "min_hours": f.MIN_FLY_HOURS,
            "hours": rows,
        }
    result["files"] = sorted(
        str(p.relative_to(out))
        for p in out.rglob("*")
        if p.is_file() and p.suffix in (".png", ".pdf", ".md")
    )
    return result


def _periods(flags: list[Any], times: list[str]) -> list[dict[str, Any]]:
    """Find the runs of consecutive flyable hours: start and last hour (UTC), and hours."""
    out, start, prev, n = [], None, None, 0
    for ok, t in zip(flags, times, strict=True):
        if ok and start is None:
            start, n = t, 0
        if ok:
            n += 1
        if not ok and start is not None:
            out.append({"start": start, "last": prev, "hours": n})
            start = None
        prev = t
    if start is not None:
        out.append({"start": start, "last": prev, "hours": n})
    return out


def main(argv: list[str] | None = None) -> int:
    """``python -m pils.weather --out DIR [--cache DIR] [--start D --end D]``: 0 when written."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="pils weather", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Folder for forecast.json, the plots and the report",
    )
    parser.add_argument("--cache", help="Folder kept between runs for the downloads")
    parser.add_argument(
        "--start", help="A past window's first day, YYYY-MM-DD at the site"
    )
    parser.add_argument("--end", help="Its last day, before today")
    args = parser.parse_args(argv)
    try:
        result = run_forecast(args.out, args.cache, args.start, args.end)
    except Exception as e:  # noqa: BLE001 - said, and the exit code tells the caller
        print(f"pils weather: {e}", file=sys.stderr)
        return 1
    print(
        f"pils weather: {len(result['pwv'])} hours written to {Path(args.out) / RESULT}"
    )
    return 0
