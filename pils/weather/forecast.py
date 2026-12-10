"""Run the SO PWV and wind forecast and keep what it found as JSON, beside its plots and report.

The forecast itself is :mod:`pils.weather.so_pwv_forecast`, kept as its author wrote it: a
script with its settings at the top, which writes its plots and its flight-day report in the
current folder and its downloads in ``CACHE_DIR``. :func:`run_forecast` runs it in a given
folder and writes ``forecast.json`` there: the hourly PWV forecast with its bands and the
measured PWV, the wind with the go/no-go (at each height, with the ensemble's spread and the
free-air temperature, for a day's distributions), the flyable periods and the files written.

Times are UTC (ISO 8601, ``Z``); the script works in the site's local time
(``so_pwv_forecast.TZ``, Chile).

A window (``start``, ``end``) sets the days: up to 15 days ahead for a forecast, and
``day`` the day of its detailed plots and flight-day report (by default the next flight day:
today until its flight hours end, then tomorrow).

A past window (ending before today) compares the models with what APEX
measured, e.g. over a campaign: the models' values for those days come from Open-Meteo's
archive of past forecasts (:data:`HISTORICAL_URL`), uncorrected (the corrections are fitted
on the last weeks only), and ``forecast.json`` adds how far each was from the measurements
(``scores``). These are the models' same-day values, not what they forecast days before.
Open-Meteo has ECMWF's from 2024 on: the windows before have GFS alone.

    python -m pils.weather --out DIR [--cache DIR] [--day D]
    python -m pils.weather --out DIR --start 2026-12-12 --end 2026-12-20 --day 2026-12-14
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
    day: str | None = None,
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
        The window, ``YYYY-MM-DD`` at the site, both days included. Ending today or later:
        a forecast over those days (up to :data:`MAX_AHEAD_DAYS` ahead, from at most
        :data:`MAX_BACK_DAYS` back). Ending before today: the models against what was
        measured then (see the module's description). Without them, the forecast from 2
        days ago to a week ahead.
    day : str, optional
        The day of the detailed plots and the flight-day report (``YYYY-MM-DD``, in the
        window). Without it, the next flight day: today until its flight hours end, then
        tomorrow (or the window's first day, if later). Not for a past window.

    Returns
    -------
    dict
        What ``forecast.json`` holds.

    Raises
    ------
    ValueError
        When ``start``/``end``/``day`` are not a window the forecast can have (one without
        the other, not dates, ``start`` after ``end``, too far ahead or back, ``day``
        outside the window or with a past one).
    RuntimeError
        When there is no forecast (no model could be downloaded).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pils.weather import so_pwv_forecast as f

    window, past = _window(f, start, end)
    report_day = _report_day(f, window, past, day)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if cache is not None and not past:
        f.CACHE_DIR = str(Path(cache).resolve())
    f.START_DATE, f.END_DATE = window or (None, None)  # None: the window follows today
    f._AUTO.clear()
    report_date = f.REPORT_DATE
    f.REPORT_DATE = report_day
    log = io.StringIO()
    here = os.getcwd()
    started = datetime.now(UTC)
    try:
        os.chdir(out)
        with (
            contextlib.redirect_stdout(_Tee(log, sys.stdout)),
            _past_settings(f, past),
        ):
            pwv, system = f.run()
    finally:
        os.chdir(here)
        plt.close("all")
        f.REPORT_DATE = report_date
    ran = (f.START_DATE, f.END_DATE)  # the days the script ran for
    if window:  # the next run follows today again
        f.START_DATE = f.END_DATE = None
        f._AUTO.clear()
    if pwv is None or system is None or not len(pwv):
        raise RuntimeError("No forecast for the window:\n" + log.getvalue()[-2000:])
    result = _result(
        f, pwv, system, f.RESULTS.get("wind"), started, out, log.getvalue()
    )
    result["window"] = {"start": ran[0], "end": ran[1], "past": past}
    result["report"] = _report(out, report_day)
    if past:
        result["models_from"] = "Open-Meteo's archive of past forecasts, uncorrected"
        result["scores"] = _scores(f, pwv, result["models"])
    tmp = out / (RESULT + ".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(out / RESULT)
    return result


# The wind ensemble's quantiles kept in forecast.json, as <name>_<lo2|lo1|med|hi1|hi2>
WIND_SPREAD = {
    "ws10": "ws10",
    "gust10": "gust10",
    "ws_layer_max": "ws_max",
    "gust_layer_max": "gust_max",
}
MAX_AHEAD_DAYS = 15  # the models reach ~16 days ahead
MAX_BACK_DAYS = (
    60  # a forecast window's start: the live models serve the last ~3 months
)


def _site_today(f: Any) -> Any:
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo(f.TZ))


def _date(text: str) -> Any:
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError as e:
        raise ValueError(f"Dates are YYYY-MM-DD: {e}") from None


def _window(
    f: Any, start: str | None, end: str | None
) -> tuple[tuple[str, str] | None, bool]:
    """Check a window: ``((start, end), past)``, or ``(None, False)`` for the usual one."""
    from datetime import timedelta

    if start is None and end is None:
        return None, False
    if start is None or end is None:
        raise ValueError("A window needs both its start and its end")
    a, b = _date(start), _date(end)
    today = _site_today(f).date()
    if a > b:
        raise ValueError(f"The window starts ({a}) after it ends ({b})")
    if b < today:
        return (a.isoformat(), b.isoformat()), True
    if b > today + timedelta(days=MAX_AHEAD_DAYS):
        raise ValueError(
            f"The models reach {MAX_AHEAD_DAYS} days ahead: the window ends by "
            f"{today + timedelta(days=MAX_AHEAD_DAYS)}"
        )
    if a < today - timedelta(days=MAX_BACK_DAYS):
        raise ValueError(
            f"A forecast's window starts {MAX_BACK_DAYS} days back at most "
            f"({today - timedelta(days=MAX_BACK_DAYS)}); one ending before today compares the past"
        )
    return (a.isoformat(), b.isoformat()), False


def _report_day(
    f: Any, window: tuple[str, str] | None, past: bool, day: str | None
) -> str | None:
    """Return the day of the detailed plots: ``day`` checked, or the next flight day."""
    from datetime import timedelta

    if past:
        if day is not None:
            raise ValueError("The detailed day is a forecast's: not for a past window")
        return None
    now = _site_today(f)
    if day is not None:
        d = _date(day)
        if window and not (_date(window[0]) <= d <= _date(window[1])):
            raise ValueError(
                f"The detailed day ({d}) is outside the window {window[0]} .. {window[1]}"
            )
        if not window and d < now.date():
            raise ValueError(f"The detailed day ({d}) is before today")
        return d.isoformat()
    # today while its flight hours are still to come, then tomorrow
    d = now.date() if now.hour < f.FLIGHT_HOURS[1] else now.date() + timedelta(days=1)
    if window:
        d = min(max(d, _date(window[0])), _date(window[1]))
    return d.isoformat()


# The flight-day report's files, by what they show (the script names them by the day)
REPORT_FILES = {
    "pwv": "report_pwv_{day}.png",
    "wind": "report_wind_{day}.png",
    "wind_hist": "report_wind_hist_{day}.png",
    "pdf": "so_flight_report_{day}.pdf",
    "md": "so_flight_report_{day}.md",
}


def _report(out: Path, day: str | None) -> dict[str, Any] | None:
    """Return the detailed day's files written (under ``so_reports/``), or None."""
    if day is None:
        return None
    files = {
        kind: f"so_reports/{name.format(day=day)}"
        for kind, name in REPORT_FILES.items()
        if (out / "so_reports" / name.format(day=day)).is_file()
    }
    return {"day": day, "files": files} if files else None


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
            # The free air above the site, and the ensemble's spread (for a day's distributions)
            "t_0": "t_0m",
            **{f"t_{h}": f"t_{h}m" for h in f.WIND_HEIGHTS_AGL},
            **{
                f"{var}_{q}": f"{name}_{q}"
                for var, name in WIND_SPREAD.items()
                for q in ("lo2", "lo1", "med", "hi1", "hi2")
            },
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
    """``python -m pils.weather --out DIR [--cache DIR] [--start D --end D] [--day D]``: 0 when written."""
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
        "--start", help="The window's first day, YYYY-MM-DD at the site"
    )
    parser.add_argument(
        "--end", help="Its last day: before today, the past against the measurements"
    )
    parser.add_argument(
        "--day", help="The day of the detailed plots (default: the next flight day)"
    )
    args = parser.parse_args(argv)
    try:
        result = run_forecast(args.out, args.cache, args.start, args.end, args.day)
    except Exception as e:  # noqa: BLE001 - said, and the exit code tells the caller
        print(f"pils weather: {e}", file=sys.stderr)
        return 1
    print(
        f"pils weather: {len(result['pwv'])} hours written to {Path(args.out) / RESULT}"
    )
    return 0
