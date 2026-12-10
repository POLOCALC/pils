"""
(pils: kept as its author wrote it, so a newer version can replace it; only the dates follow
today and the cache can be set with SO_PWV_CACHE. pils.weather.forecast runs it.)

Simons Observatory (Cerro Toco, 5,200 m) PWV forecast: multi-model, bias-corrected, nowcast,
with calibrated 1-sigma / 2-sigma bands.

Pipeline
--------
Data
  * Live forecasts (Open-Meteo) for GFS, ECMWF IFS 0.25 and extra models (ICON, AIFS, UKMO, GEM):
    pressure-level T, RH, geopotential and 500 hPa wind, integrated to PWV above 5,200 m.
    GFS and ECMWF also at 4 neighbouring grid points (+-0.25 deg).
  * History: the same, for every archived 00/12 UTC run of the last CAL_DAYS days (Single Runs API).
  * Truth: APEX radiometer (ESO archive + live APEX page), converted to 5,200 m with the ratio
    PWV(5,200 m)/PWV(5,105 m) from the model profiles hour by hour. Or SITE_TRUTH_FILE (e.g. SO's
    own radiometer), used directly.
Improvements, each tested on a hold-out (the last 25 % of the history) and kept only if it helps:
  1 correction  : bias per lead day x time of day, recency-weighted, or that plus a regression on
                  forecast PWV, 500 hPa wind and lead time (MOS)
  2 neighbours  : weighted mean over the 5 grid points instead of the nearest one
  3 lagged runs : blend with the previous run (smooths run-to-run jumps)
  4 multi-model : inverse-variance weights per lead day over all models (else GFS + ECMWF)
  5 nowcast     : carry the error measured right now forward, fading with a fitted time scale
Bands
  Error quantiles per lead day x time of day (recency-weighted), widths driven by today's
  ensemble spread scaled to the historical error, narrowed in the first hours by the nowcast skill.
Wind (drone operations)
  10 m wind and gusts from the models; wind 0-500 m above the site from pressure levels at the real
  altitude; gusts aloft estimated (10 m gust excess carried up); ensemble 1σ/2σ bands; go/no-go vs
  WIND_LIMIT / GUST_LIMIT (in WIND_UNIT: knots by default); APEX station wind for verification when the ESO table has it.
  Table: WIND = RESULTS["wind"]; plot: so_wind_forecast.png.
"""
import gzip
import hashlib
import io
import re
import shutil
import json
import math
import os
import time
import warnings
import urllib.error
import urllib.parse
import urllib.request
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# --- Configuration -----------------------------------------------------------
LAT, LON = -22.96, -67.79
TZ = "America/Santiago"
Z_SO = 5200.0              # Simons Observatory altitude [m]
Z_APEX = 5105.0            # APEX radiometer altitude [m]
H_W = 1309.0               # fallback water-vapour scale height [m]
APEX_TO_SO_FACTOR = np.exp(-(Z_SO - Z_APEX) / H_W)
ALTITUDE_FACTOR = "model"  # "model": hourly ratio from the model profiles; "fixed": APEX_TO_SO_FACTOR
ALT_FACTOR_CLIP = (0.75, 1.0)

# Plotted window (local dates); everything is queried live for it. None = today - PAST_DAYS / + FORECAST_DAYS
START_DATE = None           # pils: the window follows today (was fixed dates in the notebook)
END_DATE = None
PAST_DAYS = 2
FORECAST_DAYS = 7          # models reach ~15 days ahead

# Truth
LOCAL_FILE = None          # APEX export (CSV/TSV) instead of the ESO query; must cover the calibration period
SITE_TRUTH_FILE = None     # e.g. "so_pwv.csv": PWV measured AT the site (time + pwv columns); replaces APEX
SITE_TRUTH_TZ = "UTC"
APEX_PAGE_SOURCE = "https://www.apex-telescope.org/weather/RadioMeter/index.php"
USE_APEX_PAGE_RADIOMETER = True

# History / calibration
CAL_DAYS = 60
MAX_LEAD_DAYS = 5          # calibrated lead days; longer leads use the fitted error growth + ensemble
LEAD_DAYS = list(range(MAX_LEAD_DAYS + 1))
RUN_HOURS_UTC = [0, 12]
RUN_LATENCY_H = 6          # hours between run start and availability
HOUR_BLOCK = 6
MIN_CELL = 60
RECENCY_HALF_LIFE_DAYS = 20  # weight of a past day halves every N days (if the hold-out test keeps it)
HOLDOUT_FRACTION = 0.25
MIN_GAIN = 0.005           # a step must cut the hold-out log-RMSE by >= 0.5 % to be kept
EVAL_MAX_LEAD_H = 120
LAG_HOURS = 12             # previous run used for the lagged blend
LAG_WEIGHT = 0.3
NOWCAST_WINDOW_H = 2       # hours of measurements before 'now' used for the nowcast
NEIGHBOUR_OFFSETS = [(0.0, 0.0, 0.4), (0.25, 0.0, 0.15), (-0.25, 0.0, 0.15), (0.0, 0.25, 0.15), (0.0, -0.25, 0.15)]
CACHE_DIR = os.environ.get("SO_PWV_CACHE") or os.path.join(os.path.expanduser("~"), "so_pwv_cache")   # absolute: same cache from any folder (pils: SO_PWV_CACHE)
LIVE_CACHE_MIN = 60        # reuse live forecasts/ensembles fetched less than this many minutes ago (models update every 6 h)
N_WORKERS = 5
USE_EXTRA_MODELS = False   # True: also ICON, AIFS, UKMO, GEM (slower first download; the hold-out test decides if they help)
HISTORY_BUDGET_S = 90      # max seconds spent downloading one model's archive per run; the rest comes next run
ARCHIVE_TIMEOUT_S = 40     # give up on a single archived run after this long
# Download size. Open-Meteo's free tier: 600 calls/min, 5,000/h, 10,000/day, and a request with
# more than 10 variables or 7 days, or several locations, counts as several calls.
NEIGHBOURS = False         # True: GFS/ECMWF at 5 grid points (x5 download); can improve accuracy a little
HISTORY_TIME_STEP = None   # "hourly_3": 3x smaller archive files but weaker nowcast calibration; None = hourly
SIGMA_FALLBACK = 0.25
KAPPA_CLIP = (0.5, 5.0)
THRESHOLDS_MM = (1.0, 2.0, 2.5, 3.0)   # table columns P(PWV < x)
# Reference lines on the PWV plots: value -> (colour, line style)
PWV_LINES_MM = {1.0: ("#2ca02c", ":"), 2.0: ("#2ca02c", "--"), 2.5: ("#ff7f0e", "--"), 3.0: ("#d62728", "--")}

# Flight-day report (Markdown + PDF, with figures), written to REPORT_DIR
MAKE_REPORT = True
REPORT_DATE = None         # "YYYY-MM-DD"; None = tomorrow
FLIGHT_HOURS = (8, 17)     # local hours included (08:00 .. 17:00)
REPORT_DIR = "so_reports"
REPORT_WIND_HEIGHTS = (10, 400, 500)   # m above the site, shown in the report
RECENT_DAYS = 7            # measured PWV at the same hours over the last N days, for context

# Wind for drone operations
ENABLE_WIND = True
WIND_HEIGHTS_AGL = [10, 50, 100, 150, 200, 300, 400, 500]   # m above Z_SO
WIND_TOP_HPA = 400         # pressure levels used for winds aloft (>= this pressure)
WIND_UNIT = "kn"           # "kn" (knots), "ms" (m/s) or "kmh" (km/h): all wind output and the limits below
WIND_LIMIT = 20.0          # placeholder go/no-go limits in WIND_UNIT: set your drone's
GUST_LIMIT = 27.0
MIN_FLY_HOURS = 2           # shortest flyable period worth listing
G = 9.80665
EPS = 0.62198

COMMON_LEVELS = [600, 500, 400, 300, 250, 200]   # water above 200 hPa: < ~2 % of PWV
# phase: RH convention ("water", or "ecmwf_mixed" = water >= 0 C, ice <= -23 C, blend between).
# A wrong guess for an extra model is absorbed by its bias correction.
MODELS = {
    "gfs_seamless": {"label": "GFS", "levels": [550, 500, 400, 300, 250, 200],
                     "phase": "water", "alt_ids": ["gfs_global", "gfs025"], "neighbours": True, "panel": True},
    "ecmwf_ifs025": {"label": "ECMWF", "levels": COMMON_LEVELS, "phase": "ecmwf_mixed", "neighbours": True, "panel": True},
    "icon_global": {"label": "ICON", "extra": True, "levels": COMMON_LEVELS, "phase": "water", "alt_ids": ["icon_seamless"]},
    "ecmwf_aifs025_single": {"label": "AIFS", "extra": True, "levels": COMMON_LEVELS, "phase": "water", "alt_ids": ["ecmwf_aifs025"]},
    "ukmo_global_deterministic_10km": {"label": "UKMO", "extra": True, "levels": COMMON_LEVELS, "phase": "water"},
    "gem_global": {"label": "GEM", "extra": True, "levels": COMMON_LEVELS, "phase": "water"},
}
CORE = ["GFS", "ECMWF"]
ENSEMBLES = {"GFS": ("gfs025", "water"), "ECMWF": ("ecmwf_ifs025", "ecmwf_mixed")}
ENS_LEVELS = COMMON_LEVELS

EXTERNAL_FORECASTS = {
    "APEX GFS 5-day": {"source": "apexpage:forecast5dt", "tz": "UTC", "z_m": Z_APEX},
}

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
QUANTILES = {"lo2": 0.02275, "lo1": 0.15866, "med": 0.5, "hi1": 0.84134, "hi2": 0.97725}
GAUSS_Z = {"lo2": -2.0, "lo1": -1.0, "med": 0.0, "hi1": 1.0, "hi2": 2.0}
N_BLOCKS = 24 // HOUR_BLOCK


# --- Thermodynamics ----------------------------------------------------------
def es_water(T_c):
    return 6.112 * np.exp(17.67 * T_c / (T_c + 243.5))


def es_ice(T_c):
    return 6.112 * np.exp(22.46 * T_c / (T_c + 272.62))


def es_ref(T_c, phase):
    if phase == "water":
        return es_water(T_c)
    if phase == "ice":
        return es_ice(T_c)
    a = np.clip((T_c + 23.0) / 23.0, 0.0, 1.0) ** 2          # ECMWF mixed phase
    return a * es_water(T_c) + (1.0 - a) * es_ice(T_c)


def specific_humidity(T_c, rh_pct, p_hpa, phase):
    e = (np.clip(rh_pct, 0.0, None) / 100.0) * es_ref(T_c, phase)
    return EPS * e / (p_hpa - (1.0 - EPS) * e)


def column_pwv(p_hpa, z_m, T_c, rh, z_site=Z_SO, phase="water"):
    """PWV [mm] above z_site. q is treated as a power law in p within each layer
    (exact for an exponential profile), instead of trapezoids, which overestimate
    PWV on the coarse 600/500/400 hPa grid."""
    p_hpa, z_m, T_c, rh = map(lambda a: np.asarray(a, float), (p_hpa, z_m, T_c, rh))
    ok = np.isfinite(p_hpa) & np.isfinite(z_m) & np.isfinite(T_c) & np.isfinite(rh)
    if ok.sum() < 3:
        return np.nan, np.nan
    o = np.argsort(-p_hpa[ok])
    p, z, T, r = p_hpa[ok][o], z_m[ok][o], T_c[ok][o], rh[ok][o]
    lnq = np.log(np.maximum(specific_humidity(T, r, p, phase), 1e-9))
    lnp = np.log(p)

    # site pressure: ln p linear in z (extrapolate if site is below the lowest level)
    i = 0 if z_site < z[0] else min(np.searchsorted(z, z_site) - 1, len(z) - 2)
    lnp_s = lnp[i] + (z_site - z[i]) * (lnp[i + 1] - lnp[i]) / (z[i + 1] - z[i])
    lnq_s = lnq[i] + (lnp_s - lnp[i]) * (lnq[i + 1] - lnq[i]) / (lnp[i + 1] - lnp[i])
    p_s = math.exp(lnp_s)

    above = p < p_s
    P = np.concatenate(([p_s], p[above])) * 100.0             # Pa
    Q = np.exp(np.concatenate(([lnq_s], lnq[above])))
    p1, p2, q1, q2 = P[:-1], P[1:], Q[:-1], Q[1:]
    k = np.log(q1 / q2) / np.log(p1 / p2)
    with np.errstate(divide="ignore", invalid="ignore"):
        layer = np.where(np.abs(k + 1) > 1e-3, (q1 * p1 - q2 * p2) / (k + 1), q1 * p1 * np.log(p1 / p2))
    return float(layer.sum() / G), p_s


def column_pwv_vec(levels, Z, T, R, phase, z_sites=(Z_SO,)):
    """Vectorised column_pwv for many hours at once. Z, T, R: (n_levels, n_hours).
    Returns {z: PWV [mm] above z}. Same power-law-in-p layer integration as column_pwv."""
    p = np.asarray(levels, float)
    o = np.argsort(-p)
    p, Z, T, R = p[o], np.asarray(Z, float)[o], np.asarray(T, float)[o], np.asarray(R, float)[o]
    keep = ~(np.isnan(Z).all(1) | np.isnan(T).all(1) | np.isnan(R).all(1))
    p, Z, T, R = p[keep], Z[keep], T[keep], R[keep]
    nt = Z.shape[1] if Z.ndim == 2 else 0
    out = {z: np.full(nt, np.nan) for z in z_sites}
    if len(p) < 3 or nt == 0:
        return out
    with np.errstate(all="ignore"):
        lnq = np.log(np.maximum(specific_humidity(T, R, p[:, None], phase), 1e-9))
        lnp = np.log(p)
        P = p * 100.0
        ok_t = np.isfinite(Z).all(0) & np.isfinite(lnq).all(0)
        Q = np.exp(lnq)

        def layer(pa, qa, pb, qb):
            k = np.log(qa / qb) / np.log(pa / pb)
            v = np.where(np.abs(k + 1) > 1e-3, (qa * pa - qb * pb) / (k + 1), qa * pa * np.log(pa / pb))
            return np.where(np.abs(np.log(pa / pb)) < 1e-9, 0.0, v)

        F = layer(P[:-1, None], Q[:-1], P[1:, None], Q[1:])             # full layers
        C = np.vstack([np.cumsum(F[::-1], axis=0)[::-1], np.zeros((1, nt))])  # integral from level j up
        cols = np.arange(nt)
        for z in z_sites:
            i = np.clip((Z <= z).sum(0) - 1, 0, len(p) - 2)
            z0, z1 = Z[i, cols], Z[i + 1, cols]
            lnp_s = lnp[i] + (z - z0) * (lnp[i + 1] - lnp[i]) / (z1 - z0)
            lnq_s = lnq[i, cols] + (lnp_s - lnp[i]) * (lnq[i + 1, cols] - lnq[i, cols]) / (lnp[i + 1] - lnp[i])
            kk = np.where(z < Z[0], 0, i + 1)
            val = (layer(np.exp(lnp_s) * 100.0, np.exp(lnq_s), P[kk], Q[kk, cols]) + C[kk, cols]) / G
            val[~ok_t | (z > Z[-1])] = np.nan
            out[z] = val
    return out


# --- HTTP ----------------------------------------------------------------------
class RateLimited(Exception):
    """Open-Meteo hourly/daily limit: no point waiting inside this run."""


def _get_json_live(url, params, timeout=120):
    """Live forecast/ensemble request, reused for LIVE_CACHE_MIN minutes from the disk cache."""
    key = hashlib.md5((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:16]
    path = os.path.join(CACHE_DIR, "live", f"{key}.json.gz")
    if LIVE_CACHE_MIN and os.path.exists(path) and time.time() - os.path.getmtime(path) < 60 * LIVE_CACHE_MIN:
        with gzip.open(path, "rt") as f:
            return json.load(f)
    js = _get_json(url, params, timeout=timeout)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(js, f)
    return js


def _cache_summary():
    n, size = 0, 0
    for root, _, files in os.walk(CACHE_DIR):
        for fn in files:
            n += 1
            size += os.path.getsize(os.path.join(root, fn))
    return f"{CACHE_DIR} ({n} files, {size / 1e6:.0f} MB)" if n else f"{CACHE_DIR} (empty: first run downloads the archive)"


def _get_json(url, params, timeout=120, retries=3):
    q = url + "?" + urllib.parse.urlencode(params)
    for a in range(retries + 1):
        try:
            with urllib.request.urlopen(q, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                try:
                    reason = json.loads(e.read().decode()).get("reason", "")
                except Exception:
                    reason = ""
                if "minut" in reason.lower() and a < retries:
                    time.sleep(61)                  # per-minute limit: wait it out
                    continue
                raise RateLimited(reason or "HTTP 429 Too Many Requests")
            if e.code in (500, 502, 503, 504) and a < retries:
                time.sleep(5 * 2 ** a)
                continue
            raise


def _arr(h, key, n):
    v = h.get(key)
    return np.full(n, np.nan) if v is None else np.array([np.nan if x is None else x for x in v], float)


def _pl_vars(levels, sfx=""):
    v = [f"{x}_{l}hPa{sfx}" for l in levels for x in ("temperature", "relative_humidity", "geopotential_height")]
    return v


WIND_VARS = ["wind_speed_500hPa", "wind_direction_500hPa"]


def _points(cfg, neighbours=True):
    if neighbours and NEIGHBOURS and cfg.get("neighbours"):
        return [(LAT + a, LON + b, w) for a, b, w in NEIGHBOUR_OFFSETS]
    return [(LAT, LON, 1.0)]


def _params(model_id, cfg, pts, **extra):
    return {"latitude": ",".join(f"{p[0]:.4f}" for p in pts), "longitude": ",".join(f"{p[1]:.4f}" for p in pts),
            "models": model_id, "timezone": TZ, "hourly": ",".join(_pl_vars(cfg["levels"]) + WIND_VARS), **extra}


def frame_from_response(js, cfg, pts):
    """Open-Meteo response (one or several locations) -> hourly frame:
    lnf_c (nearest point), lnf_n (weighted over points), lnf_apex (nearest point, APEX altitude), u, v."""
    hs = [x["hourly"] for x in js] if isinstance(js, list) else [js["hourly"]]
    lv, ph = cfg["levels"], cfg["phase"]
    n = len(hs[0]["time"])
    lnp, w = [], []
    out = {"dt": pd.to_datetime(hs[0]["time"]).astype("datetime64[ns]")}
    for j, (h, pt) in enumerate(zip(hs, pts)):
        Z = np.vstack([_arr(h, f"geopotential_height_{l}hPa", n) for l in lv])
        T = np.vstack([_arr(h, f"temperature_{l}hPa", n) for l in lv])
        R = np.vstack([_arr(h, f"relative_humidity_{l}hPa", n) for l in lv])
        zs = (Z_SO, Z_APEX) if j == 0 else (Z_SO,)
        pw = column_pwv_vec(lv, Z, T, R, ph, zs)
        with np.errstate(divide="ignore", invalid="ignore"):
            ln = np.log(np.where(pw[Z_SO] > 0, pw[Z_SO], np.nan))
        if j == 0:
            out["lnf_c"] = ln
            with np.errstate(divide="ignore", invalid="ignore"):
                out["lnf_apex"] = np.log(np.where(pw[Z_APEX] > 0, pw[Z_APEX], np.nan))
            spd, dr = _arr(h, "wind_speed_500hPa", n), np.deg2rad(_arr(h, "wind_direction_500hPa", n))
            out["u"], out["v"] = -spd * np.sin(dr), -spd * np.cos(dr)
        lnp.append(ln)
        w.append(pt[2])
    L, W = np.vstack(lnp), np.array(w)[:, None]
    if len(pts) > 1:
        m = np.isfinite(L)
        with np.errstate(invalid="ignore"):
            out["lnf_n"] = np.where(m.any(0), np.nansum(np.where(m, L, 0) * W, 0) / np.sum(np.where(m, W, 0), 0), np.nan)
    else:
        out["lnf_n"] = np.full(n, np.nan)
    return pd.DataFrame(out)


def fetch_live(model, cfg, start, end):
    pts = _points(cfg)
    try:
        js = _get_json_live(FORECAST_URL, _params(model, cfg, pts, start_date=start, end_date=end))
    except Exception as exc:
        if len(pts) == 1:
            raise
        print(f"[INFO] {cfg['label']}: neighbour points refused ({exc}); nearest point only.")
        pts = pts[:1]
        js = _get_json_live(FORECAST_URL, _params(model, cfg, pts, start_date=start, end_date=end))
    f = frame_from_response(js, cfg, pts)
    if f["lnf_c"].isna().all():
        raise ValueError("no pressure-level data")
    return f


# --- History (Single Runs API) --------------------------------------------------
PROC_VERSION = "p1"   # bump to rebuild the processed-run cache after changing the physics


_STEP = {"ok": HISTORY_TIME_STEP}


def _run_key(model_id, cfg, pts):
    extra = {"temporal_resolution": _STEP["ok"]} if _STEP["ok"] else {}
    prm = _params(model_id, cfg, pts, forecast_days=min(max(LEAD_DAYS) + 2, 16), **extra)
    return prm, hashlib.md5(json.dumps(prm, sort_keys=True).encode()).hexdigest()[:10]


def _run_frame(model_id, cfg, init_utc, pts, stop=None):
    if stop is not None and stop.is_set():
        return None
    prm, key = _run_key(model_id, cfg, pts)
    prm = {**prm, "run": init_utc.strftime("%Y-%m-%dT%H:%M")}
    path = os.path.join(CACHE_DIR, f"{model_id}_{init_utc:%Y%m%dT%H}_{key}.json.gz")
    if os.path.exists(path):
        with gzip.open(path, "rt") as f:
            js = json.load(f)
    else:
        js = _get_json(SINGLE_RUNS_URL, prm, timeout=ARCHIVE_TIMEOUT_S, retries=1)
        os.makedirs(CACHE_DIR, exist_ok=True)
        with gzip.open(path, "wt") as f:
            json.dump(js, f)
    fr = frame_from_response(js, cfg, pts)
    init_local = init_utc.tz_localize("UTC").tz_convert(TZ).tz_localize(None)
    fr["lead_h"] = (fr["dt"] - init_local).dt.total_seconds() / 3600
    fr["init_ts"] = init_local
    fr = fr[(fr["lead_h"] >= 0) & (fr["lead_h"] < 24 * (max(LEAD_DAYS) + 1)) & fr["lnf_c"].notna()]
    return fr


def fetch_history(model, cfg):
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    inits = [d + pd.Timedelta(hours=hh)
             for d in pd.date_range(now_utc.normalize() - pd.Timedelta(days=CAL_DAYS), now_utc.normalize(), freq="D")
             for hh in RUN_HOURS_UTC]
    inits = [t for t in inits if t <= now_utc - pd.Timedelta(hours=RUN_LATENCY_H)]
    if not inits:
        return None
    model_id, pts = None, _points(cfg)
    probe = inits[-2] if len(inits) > 1 else inits[-1]
    for cand in [model] + cfg.get("alt_ids", []):
        for p_try in ([pts, pts[:1]] if len(pts) > 1 else [pts]):
            for _ in range(2):                       # second try only if 3-hourly steps were refused
                try:
                    _run_frame(cand, cfg, probe, p_try)
                    model_id, pts = cand, p_try
                    break
                except RateLimited as exc:
                    print(f"[WARN] {cfg['label']}: Open-Meteo limit reached ({exc}); history skipped this run.")
                    return None
                except Exception as exc:
                    last = exc
                    if _STEP["ok"] and "temporal" in str(exc).lower():
                        print("[INFO] The archive refuses 3-hourly steps; using hourly.")
                        _STEP["ok"] = None
                        continue
                    break
            if model_id:
                break
        if model_id:
            break
    if model_id is None:
        print(f"[INFO] {cfg['label']}: no archived runs ({last}).")
        return None
    # processed runs are cached as one table per model: only new runs are read or downloaded
    _, key = _run_key(model_id, cfg, pts)
    pk = os.path.join(CACHE_DIR, f"proc_{PROC_VERSION}_{model_id}_{key}.pkl")
    cached = pd.read_pickle(pk) if os.path.exists(pk) else None
    loc = lambda t: t.tz_localize("UTC").tz_convert(TZ).tz_localize(None)
    have = set(cached["init_ts"].unique()) if cached is not None else set()
    need = [t for t in inits if loc(t) not in have]
    parts = [cached[cached["init_ts"].isin([loc(t) for t in inits])]] if cached is not None else []
    fails, limited, done, budget_hit = 0, None, 0, False
    if need:
        if len(need) > 10:
            prm, _ = _run_key(model_id, cfg, pts)
            n_var = len(prm["hourly"].split(","))
            w = math.ceil(n_var / 10) * math.ceil(prm["forecast_days"] / 7) * len(pts)
            print(f"[INFO] {cfg['label']}: reading/downloading {len(need)} archived runs "
                  f"(~{w} Open-Meteo calls each if not cached, ~{w * len(need)} in total) ...")
        stop, t_dl, budget_hit = threading.Event(), time.time(), False
        with ThreadPoolExecutor(N_WORKERS) as pool:
            futs = [pool.submit(_run_frame, model_id, cfg, t, pts, stop) for t in need]
            for f in as_completed(futs):
                if not stop.is_set() and time.time() - t_dl > HISTORY_BUDGET_S:
                    stop.set()               # queued runs are skipped; the ones in flight still finish
                    budget_hit = True
                try:
                    r = f.result()
                    if r is None:
                        continue                 # skipped after the stop
                    if len(r):
                        parts.append(r)
                except RateLimited as exc:
                    limited = str(exc)
                    stop.set()
                except Exception:
                    fails += 1
                done += 1
                if len(need) > 40 and done % 40 == 0:
                    print(f"         {cfg['label']}: {done}/{len(need)}")
    if not parts:
        return None
    h = pd.concat(parts, ignore_index=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    h.to_pickle(pk)
    print(f"[INFO] {cfg['label']}: {h['init_ts'].nunique()} archived runs (models={model_id}, {len(pts)} point(s))"
          + (f", {fails} missing" if fails else "") + ".")
    if limited:
        print(f"[WARN] Open-Meteo limit reached ({limited}). Continuing with the runs fetched so far; "
              "the rest are downloaded on later runs.")
    elif need and budget_hit:
        print(f"[INFO] {cfg['label']}: download time budget ({HISTORY_BUDGET_S} s) used; the remaining runs "
              "are fetched on the next runs.")
    return h


# --- Ensembles -------------------------------------------------------------------
def _members(h, base):
    return {k[len(base):]: np.array([np.nan if v is None else v for v in vals], float)
            for k, vals in h.items() if k == base or k.startswith(base + "_member")}


def fetch_ensemble(model, phase, start, end):
    p = {"latitude": LAT, "longitude": LON, "models": model, "timezone": TZ, "start_date": start, "end_date": end}
    try:
        h = _get_json_live(ENSEMBLE_URL, {**p, "hourly": ",".join(_pl_vars(ENS_LEVELS))})["hourly"]
        T = {l: _members(h, f"temperature_{l}hPa") for l in ENS_LEVELS}
        R = {l: _members(h, f"relative_humidity_{l}hPa") for l in ENS_LEVELS}
        Z = {l: _members(h, f"geopotential_height_{l}hPa") for l in ENS_LEVELS}
        sfx = sorted(set.intersection(*[set(T[l]) & set(R[l]) & set(Z[l]) for l in ENS_LEVELS]))
        if not sfx or np.isnan(T[500][sfx[0]]).all():
            raise ValueError("no pressure-level members")
        mat = np.vstack([column_pwv_vec(ENS_LEVELS, np.vstack([Z[l][s] for l in ENS_LEVELS]),
                                        np.vstack([T[l][s] for l in ENS_LEVELS]),
                                        np.vstack([R[l][s] for l in ENS_LEVELS]), phase)[Z_SO] for s in sfx])
        print(f"[INFO] {model} ensemble: {len(sfx)} members from pressure levels.")
        return {"time": h["time"], "mat": mat, "method": "levels"}
    except Exception as exc:
        print(f"[INFO] {model} ensemble pressure levels unavailable ({exc}); trying total column.")
    try:
        h = _get_json_live(ENSEMBLE_URL, {**p, "hourly": "total_column_integrated_water_vapour"})["hourly"]
        m = _members(h, "total_column_integrated_water_vapour")
        print(f"[INFO] {model} ensemble: {len(m)} members, fractional total-column spread.")
        return {"time": h["time"], "mat": np.vstack(list(m.values())), "method": "tcwv"}
    except Exception as exc:
        print(f"[WARN] {model} ensemble unavailable ({exc}).")
        return None


def ensemble_sigma(ens_list, times):
    means, var = [], []
    for e in ens_list:
        L = pd.DataFrame(np.log(np.where(e["mat"] > 0.01, e["mat"], np.nan)).T, index=e["time"]).reindex(times)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            means.append(np.nanmean(L.values, axis=1))
            var.append(np.nanvar(L.values, axis=1, ddof=1))
    if not var:
        return np.full(len(times), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = np.nanmean(np.vstack(var), axis=0)
        if len(ens_list) > 1 and all(e["method"] == "levels" for e in ens_list):
            v = v + np.nanvar(np.vstack(means), axis=0)
        return np.sqrt(v)


# --- APEX ----------------------------------------------------------------------
_APEX_PAGE = {}


def apex_page_series(name):
    """One inline array of the APEX PWV page as a UTC-indexed Series (cached per run)."""
    if "html" not in _APEX_PAGE:
        src = APEX_PAGE_SOURCE
        if str(src).startswith("http"):
            req = urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                _APEX_PAGE["html"] = resp.read().decode("utf-8", errors="ignore")
        else:
            with open(src, encoding="utf-8", errors="ignore") as f:
                _APEX_PAGE["html"] = f.read()
    m = re.search(r"^\s*var\s+%s\s*=\s*(\[.*?\]);\s*$" % re.escape(name), _APEX_PAGE["html"], re.M)
    if m is None:
        raise ValueError(f"array '{name}' not found on the APEX page")
    arr = json.loads(m.group(1))
    t = [pd.Timestamp(a, unit="s", tz="UTC") if isinstance(a, (int, float)) else pd.Timestamp(a, tz="UTC")
         for a, _ in arr]
    s_ = pd.Series(pd.to_numeric([b for _, b in arr], errors="coerce"), index=pd.DatetimeIndex(t)).dropna().sort_index()
    return s_[~s_.index.duplicated()]


APEX_EMPTY = pd.DataFrame({"dt": pd.Series(dtype="datetime64[ns]"),
                           "pwv_apex_raw": pd.Series(dtype=float),
                           "pwv_so_shifted": pd.Series(dtype=float)})


def _to_local_naive(col):
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().mean() > 0.9:
        t = pd.to_datetime(num, unit="ms" if num.median() > 1e11 else "s", utc=True)
    else:
        t = pd.to_datetime(col, utc=True, errors="coerce", format="mixed")
    return t.dt.tz_convert(TZ).dt.tz_localize(None)


def _resample_and_shift_apex(s):
    s = s[(s["pwv_apex"] > 0.05) & (s["pwv_apex"] < 25.0)].dropna()
    if s.empty:
        return APEX_EMPTY.copy()
    s = s.set_index("dt").sort_index()
    s.index = s.index + pd.Timedelta("30min")          # bins centred on the hour
    hourly = s["pwv_apex"].resample("1h").median().dropna().reset_index()
    hourly.columns = ["dt", "pwv_apex_raw"]
    hourly["dt"] = hourly["dt"].astype("datetime64[ns]")
    hourly["pwv_so_shifted"] = hourly["pwv_apex_raw"] * APEX_TO_SO_FACTOR
    return hourly


def _parse_wdb_table(text):
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "-", "["))]
    if len(lines) < 2:
        return None
    return pd.read_csv(io.StringIO("\n".join(lines)), sep="\t" if "\t" in lines[0] else ",")


def _pick_cols(df):
    t = [c for c in df.columns if any(k in c.lower() for k in ("date", "time"))]
    v = [c for c in df.columns if "pwv" in c.lower() or "water" in c.lower()]
    return (t[0] if t else None), (v[0] if v else None)


def fetch_apex_measured(local_file=None, t_start=None, t_end=None):
    if local_file is None:
        local_file = next((c for c in ["apex_export.csv", "apex_export.tsv"] if os.path.exists(c)), None)
    if local_file and os.path.exists(local_file):
        raw = pd.read_csv(local_file, sep="\t" if local_file.lower().endswith(".tsv") else ",", comment="#")
        t_col, v_col = _pick_cols(raw)
        v_col = v_col or [c for c in raw.columns if c != t_col][0]
        s = pd.DataFrame({"dt": _to_local_naive(raw[t_col]), "pwv_apex": pd.to_numeric(raw[v_col], errors="coerce")})
        res = _resample_and_shift_apex(s)
        print(f"[INFO] {len(res)} hourly APEX records from '{local_file}' ({s['dt'].min()} -> {s['dt'].max()} local).")
        return res

    t_start = t_start if t_start is not None else pd.Timestamp(START_DATE) - pd.Timedelta("1D")
    t_end = t_end if t_end is not None else pd.Timestamp(END_DATE) + pd.Timedelta("1D")
    # hourly ESO data already downloaded: only ask ESO for what is newer (or older) than the cache
    apex_cache = os.path.join(CACHE_DIR, "apex_eso_hourly.csv.gz")
    cache = pd.read_csv(apex_cache, parse_dates=["dt"]) if os.path.exists(apex_cache) else None
    q_start = pd.Timestamp(t_start)
    if cache is not None and len(cache) and cache["dt"].min() <= q_start + pd.Timedelta("1D"):
        q_start = cache["dt"].max() - pd.Timedelta("1D")
    t0 = q_start.strftime("%Y-%m-%dT00:00:00")
    t1 = pd.Timestamp(t_end).strftime("%Y-%m-%dT23:59:59")
    eso_url = "https://archive.eso.org/wdb/wdb/asm/meteo_apex/query?" + urllib.parse.urlencode({
        "wdbo": "csv/download", "max_rows_returned": 1000000,
        "start_date": f"{t0}..{t1}", "order": "start_date"})
    text = ""
    try:
        req = urllib.request.Request(eso_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        df_eso = _parse_wdb_table(text)
        if df_eso is None:
            raise ValueError("no table in response")
        t_col, v_col = _pick_cols(df_eso)
        if t_col is None or v_col is None:
            raise ValueError(f"no time/PWV column; columns are {list(df_eso.columns)}")
        s = pd.DataFrame({"dt": _to_local_naive(df_eso[t_col]), "pwv_apex": pd.to_numeric(df_eso[v_col], errors="coerce")})
        print(f"[INFO] ESO returned {len(s)} rows, column '{v_col}', {s['dt'].min()} -> {s['dt'].max()} local"
              + (" (older hours from the local cache)." if cache is not None else "."))
        new = _resample_and_shift_apex(s)[["dt", "pwv_apex_raw"]]
        try:
            w = _apex_wind_from_eso(df_eso, t_col)
            if w is not None:
                new = new.merge(w, on="dt", how="outer")
                print(f"[INFO] APEX station wind found in the ESO table ({APEX_WIND['cols'][0]}).")
        except Exception as exc:
            print(f"[INFO] APEX wind not read ({exc}).")
        if cache is not None:   # new data replaces the cache from 2 h after the query start
            keep = cache[cache["dt"] < q_start + pd.Timedelta("2h")]
            new = pd.concat([keep, new[new["dt"] >= q_start + pd.Timedelta("2h")]], ignore_index=True)
        cache = new.sort_values("dt").drop_duplicates("dt", keep="last")
        os.makedirs(CACHE_DIR, exist_ok=True)
        cache.to_csv(apex_cache, index=False, compression="gzip")
    except Exception as exc:
        print(f"[WARN] ESO APEX query failed: {exc}\n       URL: {eso_url}")
        if text:
            print("       Response head:\n" + "\n".join("         " + l for l in text.splitlines()[:15]))
    hourly = []
    if cache is not None and len(cache):
        cache["dt"] = pd.to_datetime(cache["dt"]).astype("datetime64[ns]")
        cache = cache[(cache["dt"] >= pd.Timestamp(t_start)) & (cache["dt"] <= pd.Timestamp(t_end) + pd.Timedelta("1D"))]
        hourly.append(cache[["dt", "pwv_apex_raw"]].dropna())
        if "apex_ws" in cache and cache["apex_ws"].notna().any():
            APEX_WIND["ws"] = cache.set_index("dt")["apex_ws"].dropna()
            APEX_WIND["gust"] = cache.set_index("dt")["apex_gust"].dropna()
            APEX_WIND.setdefault("cols", ("ESO wind", "ESO gust"))
    if USE_APEX_PAGE_RADIOMETER:
        try:
            r = apex_page_series("radiometer")
            s = pd.DataFrame({"dt": r.index.tz_convert(TZ).tz_localize(None).as_unit("ns"), "pwv_apex": r.to_numpy()})
            last = hourly[0]["dt"].max() if hourly and len(hourly[0]) else None
            if last is not None:   # keep ESO where it exists, add only the newer page samples
                s = s[s["dt"] > last + pd.Timedelta("30min")]
            print(f"[INFO] APEX page radiometer: {len(s)} new samples"
                  + (f", {s['dt'].min()} -> {s['dt'].max()} local." if len(s) else "."))
            if len(s):
                hourly.append(_resample_and_shift_apex(s)[["dt", "pwv_apex_raw"]])
        except Exception as exc:
            print(f"[WARN] APEX page radiometer not read ({exc}).")
    res = APEX_EMPTY.copy()
    if hourly:
        res = pd.concat(hourly, ignore_index=True).sort_values("dt").drop_duplicates("dt", keep="first")
        res["pwv_so_shifted"] = res["pwv_apex_raw"] * APEX_TO_SO_FACTOR
        res = res.reset_index(drop=True)
    if res.empty:
        print("[INFO] No APEX data. Download a CSV from https://archive.eso.org/wdb/wdb/asm/meteo_apex/form "
              "(or Grafana) as 'apex_export.csv' and re-run.")
    return res


def norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2.0)))


def wquantile(x, w, qs):
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, c, x)


# --- Truth -----------------------------------------------------------------------
def load_site_truth():
    raw = pd.read_csv(SITE_TRUTH_FILE, sep=None, engine="python", comment="#")
    t_col, v_col = _pick_cols(raw)
    v_col = v_col or [c for c in raw.columns if c != t_col][0]
    t = pd.to_datetime(raw[t_col], errors="coerce", format="mixed")
    t = (t.dt.tz_localize(SITE_TRUTH_TZ) if t.dt.tz is None else t).dt.tz_convert(TZ).dt.tz_localize(None)
    s = pd.DataFrame({"dt": t + pd.Timedelta("30min"), "v": pd.to_numeric(raw[v_col], errors="coerce")}).dropna()
    s = s[(s["v"] > 0.02) & (s["v"] < 25)].set_index("dt")["v"].resample("1h").median().dropna()
    s.index = s.index.astype("datetime64[ns]")
    print(f"[INFO] Site truth: {len(s)} hourly values from '{SITE_TRUTH_FILE}' (no altitude conversion).")
    return s


def altitude_factor(frames):
    """Hourly PWV(5,200 m) / PWV(5,105 m) from the model profiles (median over models, shortest lead)."""
    parts = []
    for f in frames:
        if f is None or "lnf_apex" not in f:
            continue
        x = f[["dt", "lnf_c", "lnf_apex"] + (["lead_h"] if "lead_h" in f else [])].dropna(subset=["lnf_c", "lnf_apex"])
        if "lead_h" in x:
            x = x[x["lead_h"] < 24]
        parts.append(pd.DataFrame({"dt": x["dt"], "f": np.exp(x["lnf_c"] - x["lnf_apex"])}))
    if not parts:
        return pd.Series(dtype=float)
    s = pd.concat(parts).groupby("dt")["f"].median().clip(*ALT_FACTOR_CLIP)
    s.index = s.index.astype("datetime64[ns]")
    # the archive may be 3-hourly: fill the hours in between (no filling across gaps > 6 h)
    return s.resample("1h").mean().interpolate(limit=6, limit_area="inside").dropna()


# --- Inputs ------------------------------------------------------------------------
def model_inputs(H, flags, lag_source=None):
    """One model's forecast (history or live) under the chosen options -> frame with lnf."""
    base = H["lnf_c"]
    if flags["nbr"] and H["lnf_n"].notna().any():
        base = H["lnf_n"].where(H["lnf_n"].notna(), H["lnf_c"])
    out = H[["dt", "init_ts", "lead_h", "u", "v"]].copy()
    out["lnf"] = base.to_numpy()
    if flags["lag"]:
        src = out if lag_source is None else lag_source
        prev = src[["dt", "init_ts", "lnf"]].copy()
        if lag_source is None:
            prev["init_ts"] = prev["init_ts"] + pd.Timedelta(hours=LAG_HOURS)
        prev = prev.rename(columns={"lnf": "lnf_prev"}).drop_duplicates(["dt", "init_ts"])
        out = out.merge(prev, on=["dt", "init_ts"], how="left")
        out["lnf"] = np.where(out["lnf_prev"].notna(), (1 - LAG_WEIGHT) * out["lnf"] + LAG_WEIGHT * out["lnf_prev"], out["lnf"])
        out = out.drop(columns="lnf_prev")
    out["lead_d"] = (out["lead_h"] // 24).astype(int).clip(0, None)
    out["block"] = out["dt"].dt.hour // HOUR_BLOCK
    return out


def combine(inputs, weights, labels):
    """Weighted mean of ln PWV over the available models, per (dt, run); weights per lead day."""
    labels = [l for l in labels if l in inputs]
    meta = pd.concat([inputs[l][["dt", "init_ts", "lead_h", "lead_d", "block", "u", "v"]] for l in labels])
    meta = meta.drop_duplicates(["dt", "init_ts"])
    M = meta
    for l in labels:
        M = M.merge(inputs[l][["dt", "init_ts", "lnf"]].rename(columns={"lnf": l}), on=["dt", "init_ts"], how="left")
    if "lo" in inputs[labels[0]]:
        lo = pd.concat([inputs[l][["dt", "lo"]] for l in labels]).drop_duplicates("dt")
        M = M.merge(lo, on="dt", how="left")
    W = np.zeros((len(M), len(labels)))
    leads = M["lead_d"].to_numpy()
    for j, l in enumerate(labels):
        wl = {d: _w_at(weights, d, l) for d in np.unique(leads)}
        W[:, j] = pd.Series(leads).map(wl).to_numpy()
    L = M[labels].to_numpy()
    W = np.where(np.isfinite(L), W, 0.0)
    has_core = np.isfinite(M[[c for c in labels if c in CORE]].to_numpy()).any(1) if any(c in CORE for c in labels) else True
    with np.errstate(invalid="ignore", divide="ignore"):
        M["lnf"] = np.where((W.sum(1) > 0) & has_core, np.nansum(np.where(np.isfinite(L), L, 0) * W, 1) / W.sum(1), np.nan)
    return M.drop(columns=labels).dropna(subset=["lnf"])


def _w_at(weights, d, lab):
    if not weights:
        return 1.0
    ds = sorted(weights)
    dd = max([x for x in ds if x <= d] or [ds[0]])
    return weights[dd].get(lab, 0.0)


# --- Corrections -----------------------------------------------------------------------
class Correction:
    """'none' | 'bias' (per lead day x time block, shrunk to the lead-day mean) |
    'mos' (bias + ridge regression of the remainder on forecast PWV, 500 hPa wind, lead x PWV)."""
    K_SHRINK = 30.0

    def __init__(self, kind):
        self.kind = kind

    def _feats(self, df):
        a = df["lnf"].to_numpy() - self.mu
        X = np.column_stack([a, df["u"].fillna(0).to_numpy() / self.su, df["v"].fillna(0).to_numpy() / self.sv,
                             a * df["lead_h"].to_numpy() / 240.0])
        return X

    def fit(self, df, r, w):
        if self.kind == "none":
            return self
        r, w = np.asarray(r, float), np.asarray(w, float)
        d = pd.DataFrame({"lead_d": df["lead_d"].to_numpy(), "block": df["block"].to_numpy(), "r": r, "w": w})
        d["rw"] = d["r"] * d["w"]
        g = d.groupby(["lead_d", "block"])[["rw", "w"]].sum()
        gl = d.groupby("lead_d")[["rw", "w"]].sum()
        self.glob = d["rw"].sum() / d["w"].sum()
        self.lead_mean = (gl["rw"] / gl["w"]).to_dict()
        lm = g.index.get_level_values(0).map(lambda x: self.lead_mean[x])
        self.cell = ((g["rw"] + self.K_SHRINK * lm) / (g["w"] + self.K_SHRINK)).to_dict()
        if self.kind == "mos":
            self.mu = float(np.average(df["lnf"], weights=w))
            self.su = float(df["u"].std() or 1.0) or 1.0
            self.sv = float(df["v"].std() or 1.0) or 1.0
            X = self._feats(df)
            res = r - self._bias(df)
            Wx = X * w[:, None]
            lam = 1e-3 * w.sum()
            self.beta = np.linalg.solve(X.T @ Wx + lam * np.eye(X.shape[1]), Wx.T @ res)
        return self

    def _bias(self, df):
        ld, bl = df["lead_d"].to_numpy(), df["block"].to_numpy()
        out = np.array(pd.Series(self.cell).reindex(pd.MultiIndex.from_arrays([ld, bl])), dtype=float)
        miss = np.isnan(out)
        if miss.any():
            lm = np.array(pd.Series(self.lead_mean).reindex(ld[miss]), dtype=float)
            dmax = max(self.lead_mean)
            lm = np.where(np.isnan(lm), np.where(ld[miss] > dmax, self.lead_mean[dmax], self.glob), lm)
            out[miss] = lm
        return out

    def predict(self, df):
        if self.kind == "none":
            return np.zeros(len(df))
        out = self._bias(df)
        if self.kind == "mos":
            out = out + self._feats(df) @ self.beta
        return out


def recency_weights(dt, ref, on):
    if not on:
        return np.ones(len(dt))
    age = (ref - dt).dt.total_seconds().to_numpy() / 86400.0
    return 0.5 ** (np.clip(age, 0, None) / RECENCY_HALF_LIFE_DAYS)


# --- Nowcast --------------------------------------------------------------------------
NC_EDGES = [0, 3, 6, 12, 24, 48, 72]


def _since_issue(df):
    return (df["dt"] - (df["init_ts"] + pd.Timedelta(hours=RUN_LATENCY_H))).dt.total_seconds().to_numpy() / 3600


def nowcast_r0(df, e):
    """Error measured in the NOWCAST_WINDOW_H before each run became available."""
    h = _since_issue(df)
    m = (h > -NOWCAST_WINDOW_H) & (h <= 0) & np.isfinite(e)
    return pd.Series(e[m]).groupby(df["init_ts"].to_numpy()[m]).mean()


def fit_nowcast(df, e):
    h = _since_issue(df)
    r0 = nowcast_r0(df, e)
    if len(r0) < 10:
        return None
    rr = pd.Series(df["init_ts"].to_numpy()).map(r0).to_numpy()
    m = (h > 0) & (h <= NC_EDGES[-1]) & np.isfinite(e) & np.isfinite(rr)
    hh, ee, rr = h[m], e[m], rr[m]
    best = (np.mean(ee ** 2), 0.0, 6.0)
    for a in (0.25, 0.5, 0.75, 1.0):
        for tau in (2, 4, 6, 9, 12, 18, 24, 36, 48):
            mse = np.mean((ee - a * rr * np.exp(-hh / tau)) ** 2)
            if mse < best[0]:
                best = (mse, a, tau)
    _, a, tau = best
    enc = ee - a * rr * np.exp(-hh / tau)
    ratios = []
    for lo, hi in zip(NC_EDGES[:-1], NC_EDGES[1:]):
        b = (hh > lo) & (hh <= hi)
        ratios.append(float(np.clip(np.sqrt(np.mean(enc[b] ** 2) / np.mean(ee[b] ** 2)), 0.3, 1.0)) if b.sum() > 30 else 1.0)
    return {"a": a, "tau": tau, "ratios": ratios, "n_runs": int(len(r0))}


def nowcast_shift(nc, r0, h):
    """r0: error at issue time, scalar (live) or one per row (hold-out test)."""
    r0 = np.nan_to_num(np.asarray(r0, float), nan=0.0)
    if nc is None:
        return np.zeros_like(h, dtype=float)
    return np.where(h > 0, nc["a"] * r0 * np.exp(-np.clip(h, 0, None) / nc["tau"]), 0.0)


def nowcast_ratio(nc, h):
    if nc is None:
        return np.ones_like(h, dtype=float)
    idx = np.clip(np.searchsorted(NC_EDGES, h, side="left") - 1, 0, len(nc["ratios"]) - 1)
    return np.where((h > 0) & (h <= NC_EDGES[-1]), np.array(nc["ratios"])[idx], 1.0)


# --- System: fit, evaluate, ablation ---------------------------------------------------------
def build_inputs(hist, obs, flags):
    inp = {}
    for lab, H in hist.items():
        if H is None:
            continue
        x = model_inputs(H, flags)
        x["lo"] = np.log(obs.reindex(x["dt"]).to_numpy())
        inp[lab] = x
    return inp


def fit_system(inp, flags, train, ref_time):
    """train: function(frame) -> boolean mask of training rows."""
    labels = list(inp) if flags["multi"] else [l for l in CORE if l in inp]
    corr, var = {}, {}
    for lab in list(inp):
        x = inp[lab]
        m = train(x) & np.isfinite(x["lo"])
        if m.sum() < 48:
            continue
        xt = x[m]
        w = recency_weights(xt["dt"], ref_time, flags["recency"])
        corr[lab] = Correction(flags["corr"]).fit(xt, xt["lo"] - xt["lnf"], w)
        e = (xt["lo"] - xt["lnf"]).to_numpy() - corr[lab].predict(xt)
        var[lab] = pd.Series(e).groupby(xt["lead_d"].to_numpy()).var()
    labels = [l for l in labels if l in corr]
    if not labels:
        return None
    weights = {}
    for d in sorted({d for l in labels for d in var[l].index}):
        iv = {l: 1.0 / var[l][d] for l in labels if d in var[l].index and var[l][d] > 0}
        s = sum(iv.values())
        weights[d] = {l: max(v / s, 0.02) for l, v in iv.items()} if s > 0 else {}
    comb = combine(inp, weights, labels)
    m = train(comb) & np.isfinite(comb["lo"])
    ct = comb[m]
    w = recency_weights(ct["dt"], ref_time, flags["recency"])
    corr["Combined"] = Correction(flags["corr"]).fit(ct, ct["lo"] - ct["lnf"], w)
    nc = {}
    if flags["nowcast"]:
        for lab, frame in [("Combined", ct)] + [(l, inp[l][train(inp[l]) & np.isfinite(inp[l]["lo"])]) for l in inp if l in corr]:
            e = (frame["lo"] - frame["lnf"]).to_numpy() - corr[lab].predict(frame)
            nc[lab] = fit_nowcast(frame, e)
    return {"flags": dict(flags), "labels": labels, "corr": corr, "weights": weights, "nowcast": nc}


def evaluate(sysm, inp, test):
    comb = combine(inp, sysm["weights"], sysm["labels"])
    comb = comb[test(comb)]
    if comb.empty:
        return None
    pred = comb["lnf"].to_numpy() + sysm["corr"]["Combined"].predict(comb)
    e = comb["lo"].to_numpy() - pred
    h = _since_issue(comb)
    if sysm["flags"]["nowcast"] and sysm["nowcast"].get("Combined"):
        r0 = nowcast_r0(comb, e)
        rr = pd.Series(comb["init_ts"].to_numpy()).map(r0).to_numpy()
        pred = pred + nowcast_shift(sysm["nowcast"]["Combined"], np.nan_to_num(rr, nan=0.0), h)
    m = (h > 0) & (comb["lead_h"].to_numpy() <= EVAL_MAX_LEAD_H) & np.isfinite(comb["lo"].to_numpy())
    if m.sum() < 24:
        return None
    err = comb["lo"].to_numpy()[m] - pred[m]
    mm = np.exp(pred[m]) - np.exp(comb["lo"].to_numpy()[m])
    out = {"rmse_ln": float(np.sqrt(np.mean(err ** 2))), "mae_mm": float(np.mean(np.abs(mm))), "n": int(m.sum())}
    b24 = h[m] <= 24
    out["0-24h"] = float(np.sqrt(np.mean(err[b24] ** 2))) if b24.sum() > 12 else np.nan
    for lo, hi, nm in [(0, 12, "0-12h"), (12, 24, "12-24h"), (24, 48, "1-2d"), (48, 120, "2-5d")]:
        b = (h[m] > lo) & (h[m] <= hi)
        out[nm] = float(np.sqrt(np.mean(err[b] ** 2))) if b.sum() > 12 else np.nan
    return out


CORR_OPTIONS = {"none": ("none", False), "bias": ("bias", False), "bias+recency": ("bias", True), "mos+recency": ("mos", True)}


def select_improvements(hist, obs, t_end):
    """Greedy, hold-out tested: each step is kept only if it lowers the hold-out log-RMSE."""
    base = {"corr": "none", "recency": False, "nbr": False, "lag": False, "multi": False, "nowcast": False}
    inits = sorted({t for H in hist.values() if H is not None for t in H.loc[H["dt"] < t_end, "init_ts"].unique()})
    if len(inits) < 20:
        print("[WARN] Too little history for the hold-out test; using bias correction only.")
        return {**base, "corr": "bias"}, pd.DataFrame()
    t_split = inits[int(len(inits) * (1 - HOLDOUT_FRACTION))]
    train = lambda f: ((f["init_ts"] < t_split) & (f["dt"] < t_split)).to_numpy()
    test = lambda f: ((f["init_ts"] >= t_split) & (f["dt"] < t_end)).to_numpy()
    cache = {}

    def score(fl):
        key = (fl["nbr"], fl["lag"])
        if key not in cache:
            cache[key] = build_inputs(hist, obs, fl)
        s = fit_system(cache[key], fl, train, t_split)
        return evaluate(s, cache[key], test) if s else None

    rows, flags = [], dict(base)
    cur = score(flags)
    if cur is None:
        print("[WARN] Hold-out test not possible (no overlap with measurements); using bias correction only.")
        return {**base, "corr": "bias"}, pd.DataFrame()
    rows.append({"step": "raw models (GFS+ECMWF, nearest point)", "kept": True, **cur})
    # the nowcast only acts on the first hours, so it is judged on the 0-24 h error
    steps = [("correction", [(k, {"corr": c, "recency": r}) for k, (c, r) in CORR_OPTIONS.items() if k != "none"], "rmse_ln"),
             ("neighbour points", [("on", {"nbr": True})], "rmse_ln"),
             ("lagged runs", [("on", {"lag": True})], "rmse_ln"),
             ("all models", [("on", {"multi": True})], "rmse_ln"),
             ("nowcast", [("on", {"nowcast": True})], "0-24h")]
    for name, opts, metric in steps:
        best = None
        for oname, change in opts:
            res = score({**flags, **change})
            if res is None or not np.isfinite(res[metric]) or not np.isfinite(cur[metric]):
                continue
            gain = 1 - res[metric] / cur[metric]
            rows.append({"step": f"+ {name}: {oname}" + (" (judged on 0-24 h)" if metric != "rmse_ln" else ""),
                         "kept": False, "gain_pct": 100 * gain, **res})
            if gain >= MIN_GAIN and (best is None or res[metric] < best[1][metric]):
                best = (change, res, len(rows) - 1)
        if best:
            flags.update(best[0])
            cur = best[1]
            rows[best[2]]["kept"] = True
    return flags, pd.DataFrame(rows)


def residual_cells(sysm, inp, ref_time, t_end, n_folds=3):
    """Error quantiles per (label, lead day, block), non-decreasing in lead. The errors are
    out-of-fold: the system is refitted with each block of runs left out (and the weather they
    cover), so the bands include the error of the fitting itself, not just the weather."""
    inits = sorted({t for x in inp.values() for t in x.loc[x["dt"] < t_end, "init_ts"].unique()})
    span = pd.Timedelta(days=max(LEAD_DAYS) + 1)
    pieces = {}
    for blk in (np.array_split(np.array(inits), n_folds) if len(inits) >= 3 * n_folds else []):
        lo_, hi_ = pd.Timestamp(blk[0]), pd.Timestamp(blk[-1])
        train = lambda f, lo_=lo_, hi_=hi_: (((f["init_ts"] < lo_) | (f["init_ts"] > hi_)) &
                                             ((f["dt"] < lo_) | (f["dt"] > hi_ + span)) & (f["dt"] < t_end)).to_numpy()
        s_k = fit_system(inp, sysm["flags"], train, ref_time)
        if s_k is None:
            continue
        frames = {l: inp[l] for l in inp if l in s_k["corr"]}
        frames["Combined"] = combine(inp, s_k["weights"], s_k["labels"])
        for lab, x in frames.items():
            x = x[(x["init_ts"] >= lo_) & (x["init_ts"] <= hi_) & (x["dt"] < t_end) & np.isfinite(x["lo"])]
            if len(x):
                e = (x["lo"] - x["lnf"]).to_numpy() - s_k["corr"][lab].predict(x)
                pieces.setdefault(lab, []).append(pd.DataFrame({"dt": x["dt"].to_numpy(), "lead_d": x["lead_d"].to_numpy(),
                                                                "block": x["block"].to_numpy(), "e": e}))
    if not pieces:   # too little history for folds: in-sample errors
        frames = {l: inp[l] for l in inp if l in sysm["corr"]}
        frames["Combined"] = combine(inp, sysm["weights"], sysm["labels"])
        for lab, x in frames.items():
            x = x[(x["dt"] < t_end) & np.isfinite(x["lo"])]
            if len(x):
                e = (x["lo"] - x["lnf"]).to_numpy() - sysm["corr"][lab].predict(x)
                pieces[lab] = [pd.DataFrame({"dt": x["dt"].to_numpy(), "lead_d": x["lead_d"].to_numpy(),
                                             "block": x["block"].to_numpy(), "e": e})]
    cells = {}
    for lab, ps in pieces.items():
        x = pd.concat(ps, ignore_index=True)
        e = x["e"].to_numpy()
        w = recency_weights(x["dt"], ref_time, sysm["flags"]["recency"])
        for d in sorted(x["lead_d"].unique()):
            md = (x["lead_d"] == d).to_numpy()
            for b in list(range(N_BLOCKS)) + ["all"]:
                m = md if b == "all" else md & (x["block"] == b).to_numpy()
                if m.sum() < (MIN_CELL if b != "all" else 24):
                    continue
                q = wquantile(e[m], w[m], list(QUANTILES.values()))
                cells[(lab, int(d), b)] = {**dict(zip(QUANTILES, q)), "n": int(m.sum())}
    for lab in {k[0] for k in cells}:
        for b in list(range(N_BLOCKS)) + ["all"]:
            running = 0.0
            for d in sorted(k[1] for k in cells if k[0] == lab and k[2] == b):
                c = cells[(lab, d, b)]
                s = (c["hi1"] - c["lo1"]) / 2
                if 0 < s < running:
                    for k in QUANTILES:
                        c[k] = c["med"] + (c[k] - c["med"]) * running / s
                running = max(running, s)
    return cells


def _cell_sigma(c):
    return (c["hi1"] - c["lo1"]) / 2 if c else np.nan


def _sigma_growth(cells, lab):
    pts = sorted((k[1], _cell_sigma(c)) for k, c in cells.items() if k[0] == lab and k[2] == "all")
    if len(pts) < 2:
        return None
    d, s = np.array(pts, float).T
    b, a = np.polyfit(d, s ** 2, 1)
    b = max(b, 0.0)
    cap = math.sqrt(2) * CAL_META.get("sigma_clim", np.nan)
    return lambda x: min(math.sqrt(max(a + b * x, 1e-6)), cap) if np.isfinite(cap) else math.sqrt(max(a + b * x, 1e-6))


def get_cell(cells, lab, d, b):
    leads = sorted({k[1] for k in cells if k[0] == lab})
    if not leads:
        return None, "fallback"
    d_use = max([l for l in leads if l <= d] or [min(leads)])
    for key in ((lab, d_use, b), (lab, d_use, "all")):
        if key in cells:
            c, src = dict(cells[key]), f"d{d_use}"
            if d > d_use:
                f, base = _sigma_growth(cells, lab), cells.get((lab, d_use, "all"))
                if f is not None and base is not None and _cell_sigma(base) > 0:
                    k_ = max(f(d) / _cell_sigma(base), 1.0)
                    c = {k: (c["med"] + (c[k] - c["med"]) * k_ if k in QUANTILES else v) for k, v in c.items()}
                src += f" extrapolated to d{d}"
            return c, src
    return None, "fallback"


CAL_META = {}


# --- Live forecast --------------------------------------------------------------------
def live_init_local(now):
    t = (now.tz_localize(TZ).tz_convert("UTC") - pd.Timedelta(hours=RUN_LATENCY_H)).floor("6h")
    return t.tz_convert(TZ).tz_localize(None)


def live_inputs(live, hist, flags, obs, now):
    t0 = live_init_local(now)
    inp = {}
    for lab, L in live.items():
        H = L.copy()
        H["init_ts"] = t0
        H["lead_h"] = ((H["dt"] - t0).dt.total_seconds() / 3600).clip(lower=0)
        fl, src = dict(flags), None
        Hh = hist.get(lab)
        if flags["lag"] and Hh is not None:
            older = Hh.loc[Hh["init_ts"] <= t0 - pd.Timedelta(hours=6), "init_ts"]
            if len(older):
                prev = model_inputs(Hh[Hh["init_ts"] == older.max()], {**flags, "lag": False})
                # the archive may be 3-hourly: interpolate the previous run onto the live hours
                ps = prev.set_index("dt")["lnf"].sort_index()
                ps = ps[~ps.index.duplicated()]
                grid = pd.DatetimeIndex(H["dt"])
                lnf_prev = np.interp(grid.asi8, ps.index.as_unit("ns").asi8, ps.to_numpy(), left=np.nan, right=np.nan)
                src = pd.DataFrame({"dt": H["dt"].to_numpy(), "lnf": lnf_prev, "init_ts": t0}).dropna()
        if src is None:
            fl["lag"] = False
        x = model_inputs(H, fl, lag_source=src)
        x["lo"] = np.log(obs.reindex(x["dt"]).to_numpy()) if len(obs) else np.nan
        inp[lab] = x
    return inp


def ensemble_scaling(lead_d, sens, cells, lab):
    s0 = _cell_sigma(cells.get((lab, 0, "all")))
    cal = sorted(k[1] for k in cells if k[0] == lab and k[2] == "all")
    kappa = {}
    for d in sorted(set(lead_d)):
        sel = sens[lead_d == d]
        m = np.nanmedian(sel) if np.isfinite(sel).any() else np.nan
        if not cal or not np.isfinite(s0) or not np.isfinite(m) or m <= 0:
            kappa[d] = 1.0
            continue
        d_c = max([x for x in cal if x <= d] or [cal[0]])
        if d_c < d and d_c in kappa:
            kappa[d] = kappa[d_c]
            continue
        excess = max(_cell_sigma(cells[(lab, d_c, "all")]) ** 2 - s0 ** 2, 0.0)
        kappa[d] = float(np.clip(math.sqrt(excess) / m, *KAPPA_CLIP))
    return kappa, s0


def apply_live(sysm, inp, cells, now, sens_by_label):
    frames = {l: inp[l] for l in inp}
    frames["Combined"] = combine(inp, sysm["weights"], sysm["labels"])
    out, kappas = {}, {}
    for lab, x in frames.items():
        if lab not in sysm["corr"] or x.empty:
            continue
        x = x.sort_values("dt").reset_index(drop=True)
        pred = x["lnf"].to_numpy() + sysm["corr"][lab].predict(x)
        h = (x["dt"] - now).dt.total_seconds().to_numpy() / 3600
        win = (h > -NOWCAST_WINDOW_H) & (h <= 0) & np.isfinite(x["lo"].to_numpy())
        r0 = float(np.mean(x["lo"].to_numpy()[win] - pred[win])) if win.any() else np.nan
        nc = sysm["nowcast"].get(lab) if sysm["flags"]["nowcast"] else None
        center = pred + nowcast_shift(nc, r0, h)
        ratio = nowcast_ratio(nc, h) if np.isfinite(r0) else np.ones(len(x))
        sens = sens_by_label.get(lab)
        sens = sens.reindex(x["dt"]).to_numpy() if sens is not None else np.full(len(x), np.nan)
        lead_d = x["lead_d"].to_numpy()
        kappa, s0 = ensemble_scaling(lead_d, sens, cells, lab)
        kappas[lab] = kappa
        Q = {k: np.full(len(x), np.nan) for k in QUANTILES}
        sig, srcs = np.full(len(x), np.nan), np.empty(len(x), dtype=object)
        for i in range(len(x)):
            if not np.isfinite(center[i]):
                continue
            c, src = get_cell(cells, lab, int(lead_d[i]), int(x["block"].iat[i]))
            off = {k: (c[k] if c else GAUSS_Z[k] * SIGMA_FALLBACK) for k in QUANTILES}
            s_shape = (off["hi1"] - off["lo1"]) / 2
            s_tot = s_shape
            if np.isfinite(sens[i]) and sens[i] > 0:
                fl = _cell_sigma(cells.get((lab, 0, int(x["block"].iat[i])))) if (lab, 0, int(x["block"].iat[i])) in cells else s0
                fl = fl if np.isfinite(fl) else 0.6 * SIGMA_FALLBACK
                s_tot = math.sqrt(fl ** 2 + (kappa.get(lead_d[i], 1.0) * sens[i]) ** 2)
                src += f", ens x{kappa.get(lead_d[i], 1.0):.2f}"
            s_tot *= ratio[i]
            if ratio[i] < 1:
                src += f", nowcast x{ratio[i]:.2f}"
            for k in QUANTILES:
                Q[k][i] = math.exp(center[i] + off["med"] + (off[k] - off["med"]) * (s_tot / s_shape if s_shape > 0 else 1))
            sig[i], srcs[i] = s_tot, src
        df = pd.DataFrame({"dt": x["dt"], lab: np.exp(x["lnf"].to_numpy()), f"{lab}_med": Q["med"],
                           **{f"{lab}_{k}": Q[k] for k in QUANTILES if k != "med"},
                           f"{lab}_sigma": sig, f"{lab}_sens": sens, f"{lab}_src": srcs,
                           f"{lab}_nowcast_r0": r0})
        if lab == "Combined":
            df["lead_d"] = lead_d
        out[lab] = df
    cur = out["Combined"]
    for lab, df in out.items():
        if lab != "Combined":
            cur = cur.merge(df, on="dt", how="left")
    return cur, kappas


# --- External forecasts ------------------------------------------------------------------
def load_external(name, cfg, grid_dt):
    """External forecast -> hourly series on grid_dt (local), scaled to Z_SO."""
    src = cfg["source"]
    scale = math.exp(-(Z_SO - cfg.get("z_m", Z_SO)) / H_W)
    if str(src).startswith("apexpage:"):
        a = apex_page_series(src.split(":", 1)[1])
        s_ = pd.Series(a.to_numpy() * scale, index=a.index.tz_convert(TZ).tz_localize(None).as_unit("ns"))
    else:
        if str(src).startswith("http"):
            req = urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = _parse_wdb_table(resp.read().decode("utf-8", errors="ignore"))
        else:
            raw = pd.read_csv(src, sep=None, engine="python", comment="#")
        t_col, v_col = _pick_cols(raw)
        v_col = v_col or [c for c in raw.columns if c != t_col][0]
        num = pd.to_numeric(raw[t_col], errors="coerce")
        if num.notna().mean() > 0.9:
            t = pd.to_datetime(num, unit="ms" if num.median() > 1e11 else "s", utc=True)
        else:
            t = pd.to_datetime(raw[t_col], errors="coerce", format="mixed")
            t = t.dt.tz_localize(cfg.get("tz", "UTC")) if t.dt.tz is None else t
        t = t.dt.tz_convert(TZ).dt.tz_localize(None)
        s_ = pd.Series((pd.to_numeric(raw[v_col], errors="coerce") * scale).to_numpy(), index=pd.DatetimeIndex(t))
    s_ = s_.dropna().sort_index()
    s_ = s_[~s_.index.duplicated()]
    if s_.empty:
        raise ValueError("no valid rows")
    # time-linear interpolation onto the hourly grid, no extrapolation beyond its own span
    x = pd.DatetimeIndex(grid_dt).as_unit("ns").asi8
    xp = s_.index.as_unit("ns").asi8
    out = np.interp(x, xp, s_.to_numpy())
    out[(x < xp.min()) | (x > xp.max())] = np.nan
    if np.isnan(out).all():
        raise ValueError(f"it covers {s_.index.min():%d %b %H:%M} .. {s_.index.max():%d %b %H:%M} local, "
                         f"outside {START_DATE} .. {END_DATE}")
    print(f"[INFO] {name}: {len(s_)} points, {s_.index.min()} -> {s_.index.max()} local, scaled x{scale:.3f} to {Z_SO:.0f} m.")
    return out




# --- Wind for drone operations -------------------------------------------------------------
# Ground: the models' 10 m wind and gusts. Aloft: pressure-level winds interpolated to the real
# altitude Z_SO + h (the models' terrain is lower than the site, so their '100 m above ground'
# would be the wrong air). Gusts aloft are not a model output: they are estimated as the wind at
# that height plus the 10 m gust excess (gust - mean), kept constant with height. That is cautious
# for daytime mixing; at night, with a shallow stable layer, real gusts aloft are usually smaller.
APEX_WIND = {}
WIND_UNITS = {"ms": (1.0, "m/s"), "kn": (1.0 / 0.514444, "kn"), "kmh": (3.6, "km/h")}


def _apex_wind_from_eso(df_eso, t_col):
    """Keep APEX station wind (speed, gust if present) from the ESO table for verification."""
    cols = {c.lower(): c for c in df_eso.columns}
    spd = [c for l, c in cols.items() if "wind" in l and "dir" not in l and "gust" not in l]
    gst = [c for l, c in cols.items() if "gust" in l]
    if not spd:
        return None
    t = _to_local_naive(df_eso[t_col])
    s = pd.DataFrame({"dt": t + pd.Timedelta("30min"), "ws": pd.to_numeric(df_eso[spd[0]], errors="coerce")})
    if gst:
        s["g"] = pd.to_numeric(df_eso[gst[0]], errors="coerce")
    s = s[(s["ws"] >= 0) & (s["ws"] < 80)].set_index("dt").sort_index()
    if s.empty:
        return None
    APEX_WIND["cols"] = (spd[0], gst[0] if gst else f"hourly max of {spd[0]}")
    w = pd.DataFrame({"apex_ws": s["ws"].resample("1h").mean(),
                      "apex_gust": (s["g"] if gst else s["ws"]).resample("1h").max()})
    w.index = w.index.astype("datetime64[ns]")
    return w.rename_axis("dt").reset_index()


def _interp_heights(Z, X, heights):
    """X at Z_SO + h for each hour, linear in geometric height. Z, X: (n_levels, n_hours)."""
    out = np.full((len(heights), Z.shape[1]), np.nan)
    for i in range(Z.shape[1]):
        z, x = Z[:, i], X[:, i]
        ok = np.isfinite(z) & np.isfinite(x)
        if ok.sum() < 2:
            continue
        o = np.argsort(z[ok])
        zz, xx = z[ok][o], x[ok][o]
        tgt = Z_SO + np.asarray(heights, float)
        v = np.interp(tgt, zz, xx)
        v[(tgt < zz[0] - 400) | (tgt > zz[-1])] = np.nan     # no far extrapolation below the lowest level
        out[:, i] = v
    return out


def _wind_vars(levels, surface=True, gusts=True, temp=True):
    v = []
    if surface:
        v += ["wind_speed_10m", "wind_direction_10m"] + (["wind_gusts_10m"] if gusts else []) + (["temperature_2m"] if temp else [])
    for l in levels:
        v += [f"wind_speed_{l}hPa", f"wind_direction_{l}hPa", f"geopotential_height_{l}hPa"] + ([f"temperature_{l}hPa"] if temp else [])
    return v


def fetch_wind_live(model, cfg, start, end):
    lv = [l for l in cfg["levels"] if l >= WIND_TOP_HPA]
    base = {"latitude": LAT, "longitude": LON, "models": model, "timezone": TZ, "start_date": start,
            "end_date": end, "wind_speed_unit": "ms", "elevation": Z_SO}
    last = None
    for kw in ({}, {"gusts": False}, {"levels": []}):
        try:
            h = _get_json_live(FORECAST_URL, {**base, "hourly": ",".join(_wind_vars(kw.get("levels", lv), gusts=kw.get("gusts", True)))})["hourly"]
            break
        except Exception as exc:
            last = exc
    else:
        raise last
    n = len(h["time"])
    ws10, g10 = _arr(h, "wind_speed_10m", n), _arr(h, "wind_gusts_10m", n)
    out = {"dt": pd.to_datetime(h["time"]).astype("datetime64[ns]"), "ws10": ws10, "wd10": _arr(h, "wind_direction_10m", n),
           "gust10": g10, "t2m": _arr(h, "temperature_2m", n)}
    Z = np.vstack([_arr(h, f"geopotential_height_{l}hPa", n) for l in lv]) if lv else np.empty((0, n))
    if lv and np.isfinite(Z).any():
        S = np.vstack([_arr(h, f"wind_speed_{l}hPa", n) for l in lv])
        D = np.deg2rad(np.vstack([_arr(h, f"wind_direction_{l}hPa", n) for l in lv]))
        U, V = _interp_heights(Z, -S * np.sin(D), WIND_HEIGHTS_AGL), _interp_heights(Z, -S * np.cos(D), WIND_HEIGHTS_AGL)
        excess = np.clip(np.nan_to_num(g10 - ws10, nan=0.0), 0, None)
        for j, hgt in enumerate(WIND_HEIGHTS_AGL):
            sp = np.hypot(U[j], V[j])
            out[f"ws_{hgt}"] = sp
            out[f"gust_{hgt}"] = sp + excess
        Tl = np.vstack([_arr(h, f"temperature_{l}hPa", n) for l in lv])
        if np.isfinite(Tl).any():    # free-air temperature at the site altitude and aloft
            TT = _interp_heights(Z, Tl, [0] + list(WIND_HEIGHTS_AGL))
            for j, hgt in enumerate([0] + list(WIND_HEIGHTS_AGL)):
                out[f"t_{hgt}"] = TT[j]
    f = pd.DataFrame(out)
    aloft = [f"ws_{h}" for h in WIND_HEIGHTS_AGL if f"ws_{h}" in f]
    f["ws_layer_max"] = np.nanmax(np.vstack([f["ws10"]] + [f[c] for c in aloft]), axis=0) if aloft else f["ws10"]
    gcols = [f"gust_{h}" for h in WIND_HEIGHTS_AGL if f"gust_{h}" in f]
    f["gust_layer_max"] = np.nanmax(np.vstack([f["gust10"]] + [f[c] for c in gcols]), axis=0) if gcols else f["gust10"]
    return f


def fetch_wind_ensemble(model, start, end):
    """Per-member 10 m wind, 10 m gust, and layer maxima (0-500 m above the site)."""
    lv = [l for l in ENS_LEVELS if l >= WIND_TOP_HPA]
    base = {"latitude": LAT, "longitude": LON, "models": model, "timezone": TZ, "start_date": start,
            "end_date": end, "wind_speed_unit": "ms"}
    for levels in (lv, []):
        try:
            h = _get_json_live(ENSEMBLE_URL, {**base, "hourly": ",".join(_wind_vars(levels, temp=False))})["hourly"]
            break
        except Exception as exc:
            last = exc
    else:
        print(f"[INFO] {model} wind ensemble unavailable ({last}).")
        return None
    ws, g = _members(h, "wind_speed_10m"), _members(h, "wind_gusts_10m")
    S = {l: _members(h, f"wind_speed_{l}hPa") for l in levels}
    Z = {l: _members(h, f"geopotential_height_{l}hPa") for l in levels}
    res = {"time": h["time"], "ws10": [], "gust10": [], "ws_layer_max": [], "gust_layer_max": []}
    for s in sorted(ws):
        w10 = ws[s]
        g10 = g.get(s, np.full_like(w10, np.nan))
        exc = np.clip(np.nan_to_num(g10 - w10, nan=0.0), 0, None)
        lay = w10.copy()
        if levels and all(s in S[l] and s in Z[l] for l in levels):
            sp = _interp_heights(np.vstack([Z[l][s] for l in levels]), np.vstack([S[l][s] for l in levels]), WIND_HEIGHTS_AGL)
            lay = np.nanmax(np.vstack([w10, sp]), axis=0)
        res["ws10"].append(w10)
        res["gust10"].append(g10)
        res["ws_layer_max"].append(lay)
        res["gust_layer_max"].append(np.nanmax(np.vstack([g10, lay + exc]), axis=0))
    for k in ("ws10", "gust10", "ws_layer_max", "gust_layer_max"):
        res[k] = np.vstack(res[k])
    print(f"[INFO] {model} wind ensemble: {len(ws)} members" + (" with levels." if levels else ", 10 m only."))
    return res


def wind_bands(ens_list, times):
    """1σ/2σ quantiles over the pooled members (each ensemble weighted equally)."""
    out = {}
    for var in ("ws10", "gust10", "ws_layer_max", "gust_layer_max"):
        mats, wts = [], []
        for e in ens_list:
            M = pd.DataFrame(e[var].T, index=e["time"]).reindex(times).to_numpy()
            mats.append(M)
            wts.append(np.full(M.shape[1], 1.0 / M.shape[1]))
        if not mats:
            continue
        M, W = np.hstack(mats), np.concatenate(wts)
        Q = np.full((len(times), len(QUANTILES)), np.nan)
        for i in range(len(times)):
            ok = np.isfinite(M[i])
            if ok.sum() >= 5:
                Q[i] = wquantile(M[i][ok], W[ok], list(QUANTILES.values()))
        for j, k in enumerate(QUANTILES):
            out[f"{var}_{k}"] = Q[:, j]
    return out


def run_wind(models_live, fetch_start, fetch_end, win0, win1, now):
    per = {}
    for model, cfg in MODELS.items():
        if cfg["label"] not in models_live:
            continue
        try:
            per[cfg["label"]] = fetch_wind_live(model, cfg, fetch_start, fetch_end)
        except Exception as exc:
            print(f"[INFO] {cfg['label']} wind not available ({exc}).")
    if not per:
        print("[WARN] No wind forecast available.")
        return None
    grid = per[next(iter(per))]["dt"]
    W = pd.DataFrame({"dt": grid})
    cols = ["ws10", "gust10", "wd10", "ws_layer_max", "gust_layer_max", "t2m", "t_0"] + \
           [f"{p}_{h}" for h in WIND_HEIGHTS_AGL for p in ("ws", "gust", "t")]
    for c in cols:
        stack = [per[l].set_index("dt")[c].reindex(grid).to_numpy() for l in per if c in per[l]]
        if stack:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                W[c] = np.nanmedian(np.vstack(stack), axis=0)      # median of the models
    for l, f in per.items():
        W[f"{l}_ws10"] = f.set_index("dt")["ws10"].reindex(grid).to_numpy()
        W[f"{l}_gust_layer_max"] = f.set_index("dt")["gust_layer_max"].reindex(grid).to_numpy()
    ens = [e for e in (fetch_wind_ensemble(mid, fetch_start, fetch_end) for mid, _ in ENSEMBLES.values()) if e]
    W = W.assign(**wind_bands(ens, list(grid.dt.strftime("%Y-%m-%dT%H:%M"))))
    if APEX_WIND:
        W["apex_ws"] = APEX_WIND["ws"].reindex(grid).to_numpy()
        W["apex_gust"] = APEX_WIND["gust"].reindex(grid).to_numpy()
    fac = WIND_UNITS[WIND_UNIT][0]
    for c in W.columns:
        if c not in ("dt", "wd10", "flyable", "flyable_84") and not c.startswith(("t2m", "t_")) \
                and pd.api.types.is_numeric_dtype(W[c]):
            W[c] = W[c] * fac
    W["flyable"] = (W["ws_layer_max"] <= WIND_LIMIT) & (W["gust_layer_max"] <= GUST_LIMIT)
    if "gust_layer_max_hi1" in W:
        W["flyable_84"] = (W["ws_layer_max_hi1"] <= WIND_LIMIT) & (W["gust_layer_max_hi1"] <= GUST_LIMIT)
    RESULTS["wind_full"] = W
    W = W[(W["dt"] >= win0) & (W["dt"] <= win1)].reset_index(drop=True)
    wind_report(W, per, now)
    plot_wind(W, now, list(per))
    return W


def _periods(mask, dt):
    out, start, prev = [], None, None
    for m, t in zip(mask, dt):
        if m and start is None:
            start = t
        if not m and start is not None:
            out.append((start, prev))
            start = None
        prev = t
    if start is not None:
        out.append((start, prev))
    return out


def wind_report(W, per, now):
    u = WIND_UNITS[WIND_UNIT][1]
    print(f"\n=== Wind ({u}): models {', '.join(per)}; aloft = Z_SO + {WIND_HEIGHTS_AGL[0]}..{WIND_HEIGHTS_AGL[-1]} m; "
          f"limits: wind {WIND_LIMIT:g}, gust {GUST_LIMIT:g} {u} ===")
    if "apex_ws" in W and W["apex_ws"].notna().any():
        ok = W["apex_ws"].notna() & W["ws10"].notna()
        e = W.loc[ok, "ws10"] - W.loc[ok, "apex_ws"]
        print(f"APEX station wind ({APEX_WIND['cols'][0]}) vs model 10 m, {ok.sum()} h: bias {e.mean():+.1f}, "
              f"MAE {e.abs().mean():.1f} {u}" + ("; per model: " + ", ".join(
                  f"{l} {(W.loc[ok, f'{l}_ws10'] - W.loc[ok, 'apex_ws']).abs().mean():.1f}" for l in per) if len(per) > 1 else ""))
    fut = W[W["dt"] > now]
    if len(fut):
        col = "flyable_84" if "flyable_84" in fut else "flyable"
        per_ = _periods(fut[col].to_numpy(), fut["dt"])
        lbl = "84 %-confident" if col == "flyable_84" else "median-forecast"
        print(f"Flyable periods ({lbl}: wind and gust under the limits at every height 0-500 m):")
        long_ = [(a, b) for a, b in per_ if (b - a).total_seconds() / 3600 + 1 >= MIN_FLY_HOURS]
        for a, b in long_[:25]:
            hrs = (b - a).total_seconds() / 3600 + 1
            end = f"{b:%H:%M}" if b.date() == a.date() else f"{b:%a %d %b %H:%M}"
            print(f"  {a:%a %d %b %H:%M} - {end}  ({hrs:.0f} h)")
        if not long_:
            print(f"  none of {MIN_FLY_HOURS} h or longer in the window")
        if len(per_) > len(long_):
            print(f"  (+ {len(per_) - len(long_)} shorter gaps)")
    show = W[["dt", "ws10", "gust10", "wd10", "ws_layer_max", "gust_layer_max"] +
             [c for c in ["ws_layer_max_hi1", "gust_layer_max_hi1", "apex_ws", "flyable", "flyable_84"] if c in W]].copy()
    show = show.rename(columns={"ws10": "wind10", "gust10": "gust10", "wd10": "dir10", "ws_layer_max": "max wind 0-500",
                                "gust_layer_max": "max gust 0-500", "ws_layer_max_hi1": "max wind 84%",
                                "gust_layer_max_hi1": "max gust 84%", "apex_ws": "APEX wind"})
    _show(show.round({c: 1 for c in show.columns if c not in ("dt", "flyable", "flyable_84")}))


def plot_wind(W, now, models):
    u = WIND_UNITS[WIND_UNIT][1]
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 11), dpi=160, sharex=True, gridspec_kw={"height_ratios": [1, 1.1, 1]})
    t = W["dt"]
    ax = axes[0]
    for var, col, nm in (("ws10", "#1f77b4", "wind"), ("gust10", "#ff7f0e", "gust")):
        if f"{var}_lo2" in W:
            ax.fill_between(t, W[f"{var}_lo2"], W[f"{var}_hi2"], color=col, alpha=0.10, lw=0)
            ax.fill_between(t, W[f"{var}_lo1"], W[f"{var}_hi1"], color=col, alpha=0.25, lw=0, label=f"10 m {nm} ensemble 1σ / 2σ")
        ax.plot(t, W[var], color=col, lw=2, label=f"10 m {nm} (median of models)")
    for l in models:
        ax.plot(t, W[f"{l}_ws10"], lw=0.7, alpha=0.6, color="#1f77b4", ls=":")
    if "apex_ws" in W and W["apex_ws"].notna().any():
        ax.plot(t, W["apex_ws"], "o-", ms=2.3, lw=1, color="#d62728", label="APEX station wind")
        ax.plot(t, W["apex_gust"], "^", ms=2.5, color="#d62728", alpha=0.6, label="APEX station gust")
    ax.set_title("Ground: 10 m wind and gusts (dotted: individual models)", loc="left", fontweight="bold", fontsize=11)

    ax = axes[1]
    tn = mdates.date2num(t)
    H = [h for h in WIND_HEIGHTS_AGL if f"ws_{h}" in W]
    if H:
        Zm = np.vstack([W[f"ws_{h}"] for h in H])
        pc = ax.pcolormesh(tn, H, Zm, shading="nearest", cmap="viridis", vmin=0, vmax=max(np.nanmax(Zm), WIND_LIMIT * 1.3))
        Gm = np.vstack([W[f"gust_{h}"] for h in H])
        if np.isfinite(Gm).any() and len(H) > 1:
            ax.contour(tn, H, Gm, levels=[GUST_LIMIT], colors="#ff3333", linewidths=1.4)
            ax.contour(tn, H, Zm, levels=[WIND_LIMIT], colors="white", linewidths=1.2, linestyles="--")
        cax = ax.inset_axes([1.005, 0.0, 0.012, 1.0])     # keeps the time axis aligned with the other panels
        fig.colorbar(pc, cax=cax, label=f"wind [{u}]")
    ax.set_ylabel(f"height above {Z_SO:.0f} m [m]")
    ax.set_title(f"Drone layer: wind 0-500 m above the site (median of models); white dashed = wind {WIND_LIMIT:g} {u}, "
                 f"red = estimated gust {GUST_LIMIT:g} {u}", loc="left", fontweight="bold", fontsize=10)

    ax = axes[2]
    for var, col, nm in (("ws_layer_max", "#1f77b4", "max wind"), ("gust_layer_max", "#ff7f0e", "max gust")):
        if f"{var}_lo2" in W:
            ax.fill_between(t, W[f"{var}_lo2"], W[f"{var}_hi2"], color=col, alpha=0.10, lw=0)
            ax.fill_between(t, W[f"{var}_lo1"], W[f"{var}_hi1"], color=col, alpha=0.25, lw=0, label=f"{nm} ensemble 1σ / 2σ")
        ax.plot(t, W[var], color=col, lw=2, label=f"{nm} 0-500 m (median of models)")
    ax.axhline(WIND_LIMIT, color="#1f77b4", ls="--", lw=1, label=f"wind limit {WIND_LIMIT:g} {u}")
    ax.axhline(GUST_LIMIT, color="#ff7f0e", ls="--", lw=1, label=f"gust limit {GUST_LIMIT:g} {u}")
    ymax = ax.get_ylim()[1]
    if "flyable_84" in W:
        ax.fill_between(t, 0, ymax, where=W["flyable_84"], color="#2ca02c", alpha=0.18, lw=0, step="mid", label="flyable (84 % confident)")
    ax.fill_between(t, 0, ymax, where=W["flyable"], color="#2ca02c", alpha=0.08, lw=0, step="mid", label="flyable (median)")
    ax.set_ylim(0, ymax)
    ax.set_title("Worst case over 0-500 m: drone go / no-go", loc="left", fontweight="bold", fontsize=11)
    for a in (axes[0], axes[2]):
        a.set_ylabel(u)
        a.set_ylim(bottom=0)
        a.legend(loc="upper left", ncol=3, fontsize=7.5, frameon=True)
    for a in axes:
        a.grid(True, ls="--", alpha=0.3)
        if t.min() <= now <= t.max():
            a.axvline(now, color="#d62728", lw=1.0, alpha=0.7)
    span_days = (t.max() - t.min()).days
    if span_days > 6:
        axes[-1].xaxis.set_major_locator(mdates.DayLocator())
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    else:
        axes[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    axes[-1].set_xlabel(f"Local time ({TZ})", fontweight="bold")
    fig.suptitle(f"Simons Observatory ({Z_SO:.0f} m): wind and gusts for drone operations", fontweight="bold")
    plt.tight_layout()
    plt.savefig("so_wind_forecast.png")
    plt.show()


# --- Flight-day report (Markdown + PDF) ------------------------------------------------------
def _md_table(df, fmt="{:.2f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join([":---"] + ["---:"] * (len(cols) - 1)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (bool, np.bool_)):
                cells.append("yes" if v else "no")
            elif isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else fmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _pwv_samples(day, n=4000, seed=0):
    """Draws from each hour's forecast distribution (piecewise-linear in ln PWV through the
    2σ/1σ/median quantiles, linear tails), pooled over the flight hours."""
    rng = np.random.default_rng(seed)
    z_k = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    out = []
    for _, r in day.iterrows():
        x = np.log([r["Combined_lo2"], r["Combined_lo1"], r["Combined_med"], r["Combined_hi1"], r["Combined_hi2"]])
        if not np.isfinite(x).all():
            continue
        z = rng.standard_normal(n)
        v = np.interp(z, z_k, x)
        lo, hi = z < -2, z > 2
        v[lo] = x[0] + (z[lo] + 2) * (x[1] - x[0])
        v[hi] = x[4] + (z[hi] - 2) * (x[4] - x[3])
        out.append(np.exp(v))
    return np.concatenate(out) if out else np.array([])


def _band_samples(df, var, n=4000, seed=1):
    """Like _pwv_samples, for a wind variable with ensemble quantile columns var_lo2 .. var_hi2 (linear, >= 0)."""
    cols = [f"{var}_{k}" for k in ("lo2", "lo1", "med", "hi1", "hi2")]
    if not all(c in df for c in cols):
        return np.array([])
    rng, z_k, out = np.random.default_rng(seed), np.array([-2.0, -1.0, 0.0, 1.0, 2.0]), []
    for _, r in df.iterrows():
        x = np.array([r[c] for c in cols], float)
        if not np.isfinite(x).all():
            continue
        z = rng.standard_normal(n)
        v = np.interp(z, z_k, x)
        lo, hi = z < -2, z > 2
        v[lo] = x[0] + (z[lo] + 2) * (x[1] - x[0])
        v[hi] = x[4] + (z[hi] - 2) * (x[4] - x[3])
        out.append(np.clip(v, 0, None))
    return np.concatenate(out) if out else np.array([])


def _report_wind_hist(Wd, path):
    u = WIND_UNITS[WIND_UNIT][1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), dpi=150)
    probs = {}
    for ax, (v10, vlay, lim, nm) in zip(axes, (("ws10", "ws_layer_max", WIND_LIMIT, "Wind"),
                                               ("gust10", "gust_layer_max", GUST_LIMIT, "Gusts"))):
        s10, slay = _band_samples(Wd, v10), _band_samples(Wd, vlay)
        if not len(s10) and not len(slay):
            ax.text(0.5, 0.5, "no ensemble data", ha="center", transform=ax.transAxes)
            continue
        hi = np.percentile(np.r_[s10, slay], 99.5)
        bins = np.linspace(0, max(hi, lim * 1.1), 50)
        txt = []
        if len(s10):
            ax.hist(s10, bins=bins, density=True, color="#1f77b4", alpha=0.45, label=f"{nm.lower()} 10 m")
            txt.append(f"10 m: {np.mean(s10 <= lim) * 100:.0f} %")
        if len(slay):
            ax.hist(slay, bins=bins, density=True, histtype="step", lw=1.8, color="#d62728",
                    label=f"strongest {nm.lower()} 0-500 m")
            txt.append(f"0-500 m: {np.mean(slay <= lim) * 100:.0f} %")
            probs[nm] = float(np.mean(slay <= lim) * 100)
        ax.axvline(lim, color="k", ls="--", lw=1.2, label=f"limit {lim:g} {u}")
        ax.text(0.03, 0.97, f"chance per flight hour\nbelow {lim:g} {u}\n" + "\n".join(txt), transform=ax.transAxes,
                ha="left", va="top", fontsize=8, bbox=dict(boxstyle="round", fc="white", ec="#bbb", alpha=0.9))
        ax.set_xlabel(u)
        ax.set_ylabel("probability density")
        ax.set_title(f"{nm} over the flight hours (ensemble)", loc="left", fontweight="bold", fontsize=10)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return probs


def make_report(full, W, obs, sysm, ablation, now):
    day = pd.Timestamp(REPORT_DATE) if REPORT_DATE else now.normalize() + pd.Timedelta("1D")
    h0, h1 = FLIGHT_HOURS
    sel = lambda f: f[(f["dt"].dt.normalize() == day) & (f["dt"].dt.hour >= h0) & (f["dt"].dt.hour <= h1)].reset_index(drop=True)
    P = sel(full)
    Wd = sel(W) if W is not None else None
    if P.empty or P["Combined_med"].isna().all():
        print(f"[WARN] No forecast for {day:%Y-%m-%d} {h0:02d}-{h1:02d} h in the window: no report. "
              "Set END_DATE to include that day.")
        return None
    os.makedirs(REPORT_DIR, exist_ok=True)
    tag = f"{day:%Y-%m-%d}"
    u = WIND_UNITS[WIND_UNIT][1]
    lead_h = (P["dt"].min() - now).total_seconds() / 3600
    pct = lambda x: 100 * (np.exp(x) - 1)

    # ---------- numbers ----------
    med = P["Combined_med"]
    best = med.rolling(2).mean()
    ib = int(np.nanargmin(best.to_numpy())) if best.notna().any() else 0
    samples = _pwv_samples(P)
    recent = obs[(obs.index >= now - pd.Timedelta(days=RECENT_DAYS)) & (obs.index <= now)]
    recent = recent[(recent.index.hour >= h0) & (recent.index.hour <= h1)].dropna()
    summ = {
        "pwv_med": float(np.nanmedian(med)), "pwv_min": float(np.nanmin(med)), "pwv_max": float(np.nanmax(med)),
        "best": (P["dt"].iloc[max(ib - 1, 0)], P["dt"].iloc[ib], float(best.iloc[ib]) if best.notna().any() else np.nan),
        "sigma": float(pct(np.nanmedian(P["Combined_sigma"]))),
        "p_lt": {t: float(np.mean(samples < t) * 100) if len(samples) else np.nan for t in THRESHOLDS_MM},
    }
    lines = [f"# Simons Observatory flight-day forecast: {day:%A %d %B %Y}, {h0:02d}:00-{h1:02d}:00 local",
             "",
             f"Issued {now:%Y-%m-%d %H:%M} local ({TZ}), about {lead_h:.0f} h ahead. "
             f"Models: {', '.join(sysm['labels'])}"
             + (" (+ others in the blend)" if sysm["flags"]["multi"] else "") + ". "
             f"Site altitude {Z_SO:.0f} m; truth: {'site radiometer' if SITE_TRUTH_FILE else 'APEX radiometer converted to 5,200 m'}.",
             "", "## Summary", ""]
    lines += [f"- **PWV**: median {summ['pwv_med']:.2f} mm over the flight hours (hourly medians "
              f"{summ['pwv_min']:.2f}-{summ['pwv_max']:.2f} mm); 1σ uncertainty about ±{summ['sigma']:.0f} %.",
              f"- **Driest 2 h**: {summ['best'][0]:%H:%M}-{summ['best'][1] + pd.Timedelta('1h'):%H:%M} "
              f"(median {summ['best'][2]:.2f} mm).",
              "- **Chance a flight hour is below**: " + ", ".join(f"{t:g} mm {p:.0f} %" for t, p in summ["p_lt"].items()) + "."]
    if len(recent):
        lines.append(f"- **Last {RECENT_DAYS} days, same hours (measured)**: median {recent.median():.2f} mm "
                     f"(10-90 %: {recent.quantile(.1):.2f}-{recent.quantile(.9):.2f} mm).")
    if Wd is not None and len(Wd):
        fly = "flyable_84" if "flyable_84" in Wd else "flyable"
        nfly = int(Wd[fly].sum())
        per_ = [(a, b) for a, b in _periods(Wd[fly].to_numpy(), Wd["dt"])]
        lines += [f"- **Drone (0-500 m, limits wind {WIND_LIMIT:g} / gust {GUST_LIMIT:g} {u})**: {nfly} of {len(Wd)} hours flyable"
                  + (" with 84 % confidence" if fly == "flyable_84" else "")
                  + (": " + ", ".join(f"{a:%H:%M}-{b + pd.Timedelta('1h'):%H:%M}" for a, b in per_) if per_ else "") + ".",
                  f"- **Wind 10 m**: {np.nanmin(Wd['ws10']):.0f}-{np.nanmax(Wd['ws10']):.0f} {u}, gusts up to "
                  f"{np.nanmax(Wd['gust10']):.0f} {u}; **worst gust 0-500 m** {np.nanmax(Wd['gust_layer_max']):.0f} {u}"
                  + (f" (84 %: {np.nanmax(Wd['gust_layer_max_hi1']):.0f} {u})" if "gust_layer_max_hi1" in Wd else "") + "."]
        if "t2m" in Wd and Wd["t2m"].notna().any():
            lines.append(f"- **Temperature 2 m**: {np.nanmin(Wd['t2m']):.0f} to {np.nanmax(Wd['t2m']):.0f} °C"
                         + (f"; at 500 m above the site {np.nanmin(Wd['t_500']):.0f} to {np.nanmax(Wd['t_500']):.0f} °C"
                            if "t_500" in Wd and Wd["t_500"].notna().any() else "") + ".")

    # ---------- figures ----------
    f_pwv = os.path.join(REPORT_DIR, f"report_pwv_{tag}.png")
    f_wind = os.path.join(REPORT_DIR, f"report_wind_{tag}.png")
    f_whist = os.path.join(REPORT_DIR, f"report_wind_hist_{tag}.png")
    _report_pwv_figure(full, P, samples, recent, day, f_pwv, now)
    wprob = {}
    if Wd is not None and len(Wd):
        _report_wind_figure(W, Wd, day, f_wind, now)
        wprob = _report_wind_hist(Wd, f_whist)
        if wprob:
            lines.append("- **Chance a flight hour stays under the limit (strongest in 0-500 m, ensemble)**: "
                         + ", ".join(f"{k.lower()} {v:.0f} %" for k, v in wprob.items()) + ".")
    extra = []
    for src in ("so_pwv_forecast.png", "so_wind_forecast.png"):
        if os.path.exists(src):
            dst = os.path.join(REPORT_DIR, src.replace(".png", f"_{tag}.png"))
            shutil.copy(src, dst)
            extra.append(dst)

    # ---------- tables ----------
    tp = pd.DataFrame({"time": P["dt"].dt.strftime("%H:%M"), "median mm": P["Combined_med"],
                       "1σ range": [f"{a:.2f}-{b:.2f}" for a, b in zip(P["Combined_lo1"], P["Combined_hi1"])],
                       "2σ range": [f"{a:.2f}-{b:.2f}" for a, b in zip(P["Combined_lo2"], P["Combined_hi2"])],
                       **{f"P<{t:g}mm %": P[f"P_lt_{t:g}mm"].map(lambda v: f"{v:.0f}" if np.isfinite(v) else "")
                          for t in THRESHOLDS_MM},
                       "confidence": P["confidence"]})
    tw = None
    if Wd is not None and len(Wd):
        tw = pd.DataFrame({"time": Wd["dt"].dt.strftime("%H:%M")})
        for hgt in REPORT_WIND_HEIGHTS:
            ws = Wd["ws10"] if hgt == 10 else Wd.get(f"ws_{hgt}")
            gs = Wd["gust10"] if hgt == 10 else Wd.get(f"gust_{hgt}")
            if ws is not None:
                tw[f"wind {hgt} m"] = ws
                tw[f"gust {hgt} m"] = gs
        if "gust_layer_max_hi1" in Wd:
            tw["max gust 0-500 m (84 %)"] = Wd["gust_layer_max_hi1"]
        if "t2m" in Wd:
            tw["T 2 m °C"] = Wd["t2m"]
        tw["flyable"] = Wd["flyable_84"] if "flyable_84" in Wd else Wd["flyable"]

    lines += ["", "## PWV", "", f"![PWV]({os.path.basename(f_pwv)})", "", _md_table(tp), ""]
    if tw is not None:
        lines += ["## Wind, gusts and temperature", "", f"Wind and gusts in {u}. Gusts above 10 m are estimated "
                  "(10 m gust excess carried up).", "", f"![Wind]({os.path.basename(f_wind)})", "",
                  f"![Wind distribution]({os.path.basename(f_whist)})", "", _md_table(tw, fmt="{:.1f}"), ""]
    fl = sysm["flags"]
    lines += ["## How this was made", "",
              f"- Correction: {fl['corr']}{' (recency-weighted)' if fl['recency'] else ''}; neighbours "
              f"{'on' if fl['nbr'] else 'off'}; lagged runs {'on' if fl['lag'] else 'off'}; "
              f"{'all models' if fl['multi'] else 'GFS + ECMWF'}; nowcast {'on' if fl['nowcast'] else 'off'}.",
              "- PWV bands: error quantiles from past forecasts vs measurements, widened by today's ensemble spread.",
              "- Wind: median of the models, not corrected against measurements (APEX's station is a different site); "
              "wind bands are the ensemble spread.",
              "- The 'chance below' figures are per flight hour, not for the whole window at once."]
    if len(ablation):
        a = ablation[ablation["kept"]].iloc[-1]
        lines.append(f"- Hold-out error of the final forecast: {100 * a['rmse_ln']:.0f} % overall, "
                     f"{100 * a['0-12h']:.0f} % in the first 12 h.")
    for e in extra:
        lines += ["", f"![]({os.path.basename(e)})"]
    md_path = os.path.join(REPORT_DIR, f"so_flight_report_{tag}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    pdf_path = os.path.join(REPORT_DIR, f"so_flight_report_{tag}.pdf")
    _report_pdf(pdf_path, lines, tp, tw, [f_pwv] + ([f_wind, f_whist] if tw is not None else []) + extra)
    print(f"\n[REPORT] {os.path.abspath(md_path)}\n[REPORT] {os.path.abspath(pdf_path)}")
    return md_path


def _flight_span(ax, day):
    for hh in (FLIGHT_HOURS[0], FLIGHT_HOURS[1]):
        ax.axvline(day + pd.Timedelta(hours=hh), color="#555", lw=1.2, ls="-.", alpha=0.8)


def _report_pwv_figure(full, P, samples, recent, day, path, now):
    d0, d1 = day + pd.Timedelta(hours=max(FLIGHT_HOURS[0] - 3, 0)), day + pd.Timedelta(hours=min(FLIGHT_HOURS[1] + 4, 24))
    F = full[(full["dt"] >= d0) & (full["dt"] <= d1)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150, gridspec_kw={"width_ratios": [1.7, 1]})
    a1.fill_between(F["dt"], F["Combined_lo2"], F["Combined_hi2"], color="#111", alpha=0.10, lw=0, label="2σ")
    a1.fill_between(F["dt"], F["Combined_lo1"], F["Combined_hi1"], color="#111", alpha=0.25, lw=0, label="1σ")
    a1.plot(F["dt"], F["Combined_med"], color="#111", lw=2, label="forecast (median)")
    for lab, col in (("GFS", "#1f77b4"), ("ECMWF", "#ff7f0e")):
        if f"{lab}_med" in F:
            a1.plot(F["dt"], F[f"{lab}_med"], color=col, lw=1, alpha=0.8, label=lab)
    for c in [c for c in F.columns if c.startswith("ext:")]:
        if F[c].notna().any():
            a1.plot(F["dt"], F[c], "s-", ms=3, lw=1, color="#d62728", alpha=0.6, label=c[4:])
    for val, (c, ls) in PWV_LINES_MM.items():
        a1.axhline(val, color=c, ls=ls, lw=0.9)
    _flight_span(a1, day)
    a1.set_ylim(0, max(np.nanmax(F["Combined_hi2"]) * 1.05, max(PWV_LINES_MM, default=0) * 1.1))
    a1.set_ylabel("PWV at 5,200 m [mm]")
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    a1.set_title(f"PWV {day:%a %d %b} (dash-dot lines: flight hours)", loc="left", fontweight="bold", fontsize=10)
    a1.legend(fontsize=7.5, ncol=3, loc="upper left")
    a1.grid(alpha=0.3)
    if len(samples):
        hi = np.percentile(samples, 99.5)
        bins = np.linspace(0, max(hi, max(PWV_LINES_MM, default=0) * 1.05), 50)
        a2.hist(samples, bins=bins, density=True, color="#444", alpha=0.6, label="forecast, flight hours")
        for val, (c, ls) in PWV_LINES_MM.items():
            a2.axvline(val, color=c, ls=ls, lw=1)
        a2.text(0.97, 0.55, "chance per flight hour\n" + "\n".join(f"PWV < {v:g} mm: {np.mean(samples < v) * 100:.0f} %"
                                                                  for v in PWV_LINES_MM),
                transform=a2.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec="#bbb", alpha=0.9))
        a2.set_xlabel("PWV [mm]")
        a2.set_ylabel("probability density")
        a2.set_title("PWV distribution over the flight hours", loc="left", fontweight="bold", fontsize=10)
        a2.legend(fontsize=7.5, loc="upper right")
        a2.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _report_wind_figure(W, Wd, day, path, now):
    u = WIND_UNITS[WIND_UNIT][1]
    d0, d1 = day + pd.Timedelta(hours=max(FLIGHT_HOURS[0] - 3, 0)), day + pd.Timedelta(hours=min(FLIGHT_HOURS[1] + 4, 24))
    F = W[(W["dt"] >= d0) & (W["dt"] <= d1)]
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), dpi=150, sharex=True)
    cols = {10: "#1f77b4", 400: "#9467bd", 500: "#d62728"}
    for ax, kind in zip(axes[:2], ("wind", "gust")):
        base10 = "ws10" if kind == "wind" else "gust10"
        if f"{base10}_lo1" in F:
            ax.fill_between(F["dt"], F[f"{base10}_lo1"], F[f"{base10}_hi1"], color=cols[10], alpha=0.15, lw=0,
                            label="10 m ensemble 1σ")
        for hgt in REPORT_WIND_HEIGHTS:
            c = base10 if hgt == 10 else f"{'ws' if kind == 'wind' else 'gust'}_{hgt}"
            if c in F:
                ax.plot(F["dt"], F[c], lw=2 if hgt == 10 else 1.5, color=cols.get(hgt, None),
                        label=f"{kind} {hgt} m" + (" (estimated)" if kind == "gust" and hgt != 10 else ""))
        lim = WIND_LIMIT if kind == "wind" else GUST_LIMIT
        ax.axhline(lim, color="k", ls="--", lw=1, label=f"limit {lim:g} {u}")
        fly = "flyable_84" if "flyable_84" in F else "flyable"
        ax.fill_between(F["dt"], 0, 1, where=F[fly], transform=ax.get_xaxis_transform(), color="#2ca02c",
                        alpha=0.12, lw=0, step="mid", label="flyable 0-500 m")
        ax.set_ylabel(u)
        ax.set_ylim(bottom=0)
        ax.set_title(("Wind" if kind == "wind" else "Gusts") + " at 10, 400 and 500 m above the site",
                     loc="left", fontweight="bold", fontsize=10)
        ax.legend(fontsize=7.5, ncol=4, loc="upper left")
    ax = axes[2]
    if "t2m" in F:
        ax.plot(F["dt"], F["t2m"], color="#d62728", lw=2, label="2 m (at 5,200 m)")
    for hgt, c in ((0, "#ff7f0e"), (500, "#1f77b4")):
        if f"t_{hgt}" in F:
            ax.plot(F["dt"], F[f"t_{hgt}"], color=c, lw=1.3, ls="--", label=f"free air {hgt} m above the site")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_ylabel("°C")
    ax.set_title("Temperature", loc="left", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    for a in axes:
        _flight_span(a, day)
        a.grid(alpha=0.3)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.suptitle(f"Drone conditions {day:%a %d %b %Y} (dash-dot lines: flight hours)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _report_pdf(path, lines, tp, tw, images):
    """A4 PDF: page 1 summary + PWV table, page 2 wind table + wind figure, then the other figures."""
    from matplotlib.backends.backend_pdf import PdfPages
    import textwrap
    A4 = (8.27, 11.69)

    def cell(v, fmt):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else fmt.format(v)
        return str(v)

    def table(fig, rect, df, fmt):
        ax = fig.add_axes(rect)
        ax.axis("off")
        t = ax.table(cellText=[[cell(v, fmt) for v in r] for r in df.to_numpy()],
                     colLabels=[textwrap.fill(str(c), 11) for c in df.columns], loc="upper center", cellLoc="center")
        t.auto_set_font_size(False)
        t.set_fontsize(7)
        t.scale(1, 1.5)
        for (r, _), c in t.get_celld().items():
            if r == 0:
                c.set_height(c.get_height() * 1.8)
                c.set_facecolor("#eeeeee")

    def image(fig, rect, path_):
        if os.path.exists(path_):
            ax = fig.add_axes(rect)
            ax.imshow(plt.imread(path_))
            ax.axis("off")

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=A4)
        y = 0.965
        for ln in lines[: lines.index("## PWV") if "## PWV" in lines else len(lines)]:
            if not ln.strip():
                y -= 0.008
                continue
            big, head, bullet = ln.startswith("# "), ln.startswith("## "), ln.startswith("- ")
            txt = ln.lstrip("#- ").replace("**", "")
            for k, part in enumerate(textwrap.wrap(txt, 62 if big else 105)):
                fig.text(0.09 if bullet else 0.06, y, ("• " if bullet and k == 0 else "  " if bullet else "") + part,
                         fontsize=13 if big else 11 if head else 8.5, fontweight="bold" if (big or head) else "normal", va="top")
                y -= 0.026 if big else 0.019
        y -= 0.02
        fig.text(0.06, y, "PWV by hour (mm)", fontsize=11, fontweight="bold", va="top")
        table(fig, [0.04, 0.03, 0.92, y - 0.05], tp, "{:.2f}")
        pdf.savefig(fig)
        plt.close(fig)

        rest = list(images)
        if tw is not None:
            fig = plt.figure(figsize=A4)
            fig.text(0.06, 0.965, f"Wind and gusts by hour ({WIND_UNITS[WIND_UNIT][1]}) and temperature", fontsize=11,
                     fontweight="bold", va="top")
            table(fig, [0.03, 0.55, 0.94, 0.39], tw, "{:.1f}")
            wind_img = next((i for i in rest if "report_wind_" in i), None)
            if wind_img:
                image(fig, [0.02, 0.02, 0.96, 0.5], wind_img)
                rest.remove(wind_img)
            pdf.savefig(fig)
            plt.close(fig)
        # remaining figures: A4 portrait, full width, stacked top to bottom
        fig, y = None, 0.0
        for img in rest:
            if not os.path.exists(img):
                continue
            h_, w_ = plt.imread(img).shape[:2]
            hh = min(0.92 * A4[0] * h_ / w_ / A4[1], 0.92)     # height as a fraction of the page
            if fig is None or y - hh < 0.03:
                if fig is not None:
                    pdf.savefig(fig)
                    plt.close(fig)
                fig, y = plt.figure(figsize=A4), 0.97
            image(fig, [0.04, y - hh, 0.92, hh], img)
            y -= hh + 0.02
        if fig is not None:
            pdf.savefig(fig)
            plt.close(fig)


# --- Pipeline ----------------------------------------------------------------------------
RESULTS = {}
_AUTO = {}


def resolve_dates(now):
    global START_DATE, END_DATE
    today = now.normalize()
    if START_DATE is None or _AUTO.get("start"):
        START_DATE, _AUTO["start"] = (today - pd.Timedelta(days=PAST_DAYS)).strftime("%Y-%m-%d"), True
    if END_DATE is None or _AUTO.get("end"):
        END_DATE, _AUTO["end"] = (today + pd.Timedelta(days=FORECAST_DAYS)).strftime("%Y-%m-%d"), True
    ahead = (pd.Timestamp(END_DATE) - today).days
    if ahead > 15:
        print(f"[WARN] END_DATE is {ahead} days ahead; the models stop at ~15 days.")
    print(f"[INFO] Window {START_DATE} .. {END_DATE} (local).")


def _show(df):
    try:
        display(df)   # noqa: F821  (Jupyter)
    except NameError:
        print(df.to_string())


_T = {}


def _tick(stage):
    t = time.time()
    if "last" in _T:
        print(f"[TIME] {stage}: {t - _T['last']:.1f} s")
    _T["last"] = t


def run():
    _T.clear()
    RESULTS.clear()
    APEX_WIND.clear()
    _tick("start")
    print(f"[INFO] Cache: {_cache_summary()}")
    now = pd.Timestamp.now(tz=TZ).tz_localize(None)
    resolve_dates(now)
    # fetch from yesterday at the latest, so the nowcast sees the last measurements; crop for display
    fetch_start = min(pd.Timestamp(START_DATE), now.normalize() - pd.Timedelta("1D")).strftime("%Y-%m-%d")
    win0, win1 = pd.Timestamp(START_DATE), pd.Timestamp(END_DATE) + pd.Timedelta("23h")
    horizon = (now.normalize() + pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    fetch_end = min(END_DATE, horizon)
    if pd.Timestamp(START_DATE) > pd.Timestamp(horizon):
        print(f"[WARN] {START_DATE} .. {END_DATE} is beyond the models' range (they reach {horizon}). "
              f"Try again from {(pd.Timestamp(START_DATE) - pd.Timedelta(days=15)).strftime('%Y-%m-%d')}.")
        return None, None

    live = {}
    for model, cfg in MODELS.items():
        if cfg.get("extra") and not USE_EXTRA_MODELS:
            continue
        try:
            live[cfg["label"]] = fetch_live(model, cfg, fetch_start, fetch_end)
        except Exception as exc:
            print(f"[INFO] {cfg['label']} not available for this window ({exc}); skipped.")
    if not any(c in live for c in CORE):
        raise RuntimeError("Neither GFS nor ECMWF could be fetched.")
    print("[INFO] Live models: " + ", ".join(live))
    _tick("live forecasts")
    hist = {cfg["label"]: fetch_history(m, cfg) for m, cfg in MODELS.items() if cfg["label"] in live}
    hist = {k: v for k, v in hist.items() if v is not None}
    _tick("archived runs")
    t_end = min(pd.Timestamp(START_DATE), now)

    # truth at 5,200 m
    if SITE_TRUTH_FILE:
        obs = load_site_truth()
        fac = pd.Series(dtype=float)
    else:
        t0 = min(now - pd.Timedelta(days=CAL_DAYS + 1), pd.Timestamp(fetch_start) - pd.Timedelta("1D"))
        apex = fetch_apex_measured(LOCAL_FILE, t0, pd.Timestamp(END_DATE) + pd.Timedelta("1D"))
        fac = altitude_factor(list(hist.values()) + list(live.values())) if ALTITUDE_FACTOR == "model" else pd.Series(dtype=float)
        f = fac.reindex(apex["dt"]).fillna(APEX_TO_SO_FACTOR).to_numpy() if len(fac) else APEX_TO_SO_FACTOR
        obs = pd.Series(apex["pwv_apex_raw"].to_numpy() * f, index=pd.DatetimeIndex(apex["dt"]).as_unit("ns"))
        if len(fac):
            fw = fac[(fac.index >= win0) & (fac.index <= win1)]
            print(f"[INFO] APEX -> 5,200 m factor from model profiles: median {fac.median():.3f} "
                  f"(5-95 %: {fac.quantile(.05):.3f}-{fac.quantile(.95):.3f}; fixed value was {APEX_TO_SO_FACTOR:.3f})"
                  + (f"; in window {fw.min():.3f}-{fw.max():.3f}" if len(fw) else "") + ".")
    _tick("APEX measurements")
    o = np.log(obs[(obs.index < t_end) & (obs > 0)])
    CAL_META["sigma_clim"] = float(o.std()) if len(o) > 48 else np.nan

    # choose improvements on the hold-out, then refit everything on all history
    flags, ablation = select_improvements(hist, obs, t_end) if hist else (
        {"corr": "none", "recency": False, "nbr": False, "lag": False, "multi": False, "nowcast": False}, pd.DataFrame())
    inp = build_inputs(hist, obs, flags) if hist else {}
    sysm = fit_system(inp, flags, lambda f: (f["dt"] < t_end).to_numpy(), t_end) if inp else None
    if sysm is None:
        print("[WARN] No calibration possible: raw models, equal weights, fallback bands.")
        sysm = {"flags": {**flags, "corr": "none", "nowcast": False}, "labels": [c for c in CORE if c in live],
                "corr": {l: Correction("none") for l in list(live) + ["Combined"]}, "weights": {}, "nowcast": {}}
        cells = {}
    else:
        for l in live:   # a model with live data but no usable history keeps its raw values
            sysm["corr"].setdefault(l, Correction("none"))
        cells = residual_cells(sysm, inp, t_end, t_end)

    _tick("hold-out test and calibration")
    # ensembles -> spread per label
    ens = {lab: fetch_ensemble(mid, ph, fetch_start, fetch_end) for lab, (mid, ph) in ENSEMBLES.items() if lab in live}
    tgrid = live[next(c for c in CORE if c in live)]["dt"]
    tstr = list(tgrid.dt.strftime("%Y-%m-%dT%H:%M"))
    sens = {lab: pd.Series(ensemble_sigma([e], tstr), index=tgrid.to_numpy()) for lab, e in ens.items() if e}
    allens = [e for e in ens.values() if e]
    if allens:
        sens["Combined"] = pd.Series(ensemble_sigma(allens, tstr), index=tgrid.to_numpy())

    linp = live_inputs(live, hist, sysm["flags"], obs, now)
    cur, kappas = apply_live(sysm, linp, cells, now, sens)
    cur["pwv_so_shifted"] = obs.reindex(cur["dt"]).to_numpy() if len(obs) else np.nan
    for thr in THRESHOLDS_MM:
        cur[f"P_lt_{thr:g}mm"] = 100 * norm_cdf((math.log(thr) - np.log(cur["Combined_med"])) / cur["Combined_sigma"])
    cur["confidence"] = np.select([cur["Combined_sigma"] <= 0.20, cur["Combined_sigma"] <= 0.35], ["HIGH", "MEDIUM"], "LOW")
    EXT = []
    for name, cfg in EXTERNAL_FORECASTS.items():
        try:
            cur[f"ext:{name}"] = load_external(name, cfg, cur["dt"])
            EXT.append(name)
        except Exception as exc:
            print(f"[INFO] {name} not shown: {exc}.")
    full = cur
    cur = cur[(cur["dt"] >= win0) & (cur["dt"] <= win1)].reset_index(drop=True)
    if cur.empty or cur["Combined_med"].isna().all():
        print(f"[WARN] No model data inside {START_DATE} .. {END_DATE} (the models reach {horizon}).")
        return cur, sysm

    _tick("ensembles and live forecast")
    report(cur, full, sysm, ablation, cells, kappas, EXT, now, t_end, hist)
    plot(cur, now, n_cal=len(cells), ext=EXT, flags=sysm["flags"])
    _tick("PWV report and plot")
    if ENABLE_WIND:
        try:
            RESULTS["wind"] = run_wind(list(live), fetch_start, fetch_end, win0, win1, now)
        except Exception as exc:
            print(f"[WARN] Wind forecast failed ({exc}).")
        _tick("wind")
    if MAKE_REPORT:
        try:
            RESULTS["report"] = make_report(full, RESULTS.get("wind_full"), obs, sysm, ablation, now)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"[WARN] Report failed ({exc}).")
        _tick("report")
    RESULTS["pwv"] = cur
    return cur, sysm


def report(cur, full, sysm, ablation, cells, kappas, EXT, now, t_end, hist):
    pct = lambda x: 100 * (np.exp(x) - 1)
    fl = sysm["flags"]
    if len(ablation):
        print(f"\n=== Hold-out test of each improvement (last {HOLDOUT_FRACTION:.0%} of the history, "
              f"lead <= {EVAL_MAX_LEAD_H} h; log-RMSE ~ fractional error) ===")
        a = ablation.copy()
        for c in ["rmse_ln", "0-12h", "12-24h", "1-2d", "2-5d"]:
            a[c] = (100 * a[c]).round(1)
        a = a.rename(columns={"rmse_ln": "err %", "0-12h": "0-12h %", "12-24h": "12-24h %", "1-2d": "1-2d %",
                              "2-5d": "2-5d %", "mae_mm": "MAE mm", "gain_pct": "gain %"})
        cols = ["step", "kept", "gain %", "err %", "0-12h %", "12-24h %", "1-2d %", "2-5d %", "MAE mm", "n"]
        print(a[[c for c in cols if c in a]].round(3).to_string(index=False))
    print(f"\nUsed: correction={fl['corr']}{' (recency-weighted)' if fl['recency'] else ''}, "
          f"neighbours={'on' if fl['nbr'] else 'off'}, lagged runs={'on' if fl['lag'] else 'off'}, "
          f"models={'all available' if fl['multi'] else 'GFS+ECMWF'}, nowcast={'on' if fl['nowcast'] else 'off'}")
    if sysm["weights"]:
        W = pd.DataFrame(sysm["weights"]).T.sort_index()
        W.index.name = "lead_d"
        print("\nCombined-forecast weights by lead day:\n" + W.round(2).to_string())
    nc = sysm["nowcast"].get("Combined") if fl["nowcast"] else None
    if nc:
        print(f"\nNowcast: error now x{nc['a']:.2f}, fading with time scale {nc['tau']} h "
              f"(fitted on {nc['n_runs']} runs). Band width vs no nowcast: "
              + ", ".join(f"{a}-{b} h x{r:.2f}" for a, b, r in zip(NC_EDGES[:-1], NC_EDGES[1:], nc["ratios"])))
        r0 = cur["Combined_nowcast_r0"].iloc[0] if len(cur) else np.nan
        if np.isfinite(r0):
            print(f"         Error right now: forecast {'too dry' if r0 > 0 else 'too wet'} by {abs(pct(r0)):.0f} %; "
                  "corrected forward.")
        else:
            print("         No APEX measurement in the last hours: nowcast not applied.")

    ov = cur[cur["pwv_so_shifted"].notna() & (cur["dt"] >= t_end)]
    if len(ov):
        print(f"\n=== Out-of-sample check, {len(ov)} measured hours in the window (not used for fitting) ===")
        o = ov["pwv_so_shifted"]
        for lab in ["Combined"] + [c for c in CORE if f"{c}_lo1" in ov]:
            in1 = ((o >= ov[f"{lab}_lo1"]) & (o <= ov[f"{lab}_hi1"])).mean() * 100
            in2 = ((o >= ov[f"{lab}_lo2"]) & (o <= ov[f"{lab}_hi2"])).mean() * 100
            print(f"{lab:9s} inside 1σ {in1:5.1f}% (68.3) | 2σ {in2:5.1f}% (95.4)")

    print("\n=== Forecast comparison (measured hours in the window; future: vs our median) ===")
    labs = ["Combined"] + [c for c in full.columns if c in [m["label"] for m in MODELS.values()]]
    cand = {"Combined (corrected)": cur["Combined_med"], "Combined (raw)": cur["Combined"]}
    for l in labs[1:]:
        cand[f"{l} (corrected)"] = cur[f"{l}_med"]
        cand[f"{l} (raw)"] = cur[l]
    cand.update({n: cur[f"ext:{n}"] for n in EXT})
    obs, rows = cur["pwv_so_shifted"], []
    for n, f in cand.items():
        ok = obs.notna() & f.notna()
        r = {"forecast": n, "hours": int(ok.sum())}
        if ok.any():
            e = f[ok] - obs[ok]
            r.update({"bias mm": e.mean(), "MAE mm": e.abs().mean(), "RMSE mm": np.sqrt((e ** 2).mean())})
        fut = f.notna() & (cur["dt"] > now) & cur["Combined_med"].notna()
        if fut.any():
            r["future vs our median %"] = 100 * (np.exp(np.mean(np.log(f[fut] / cur.loc[fut, "Combined_med"]))) - 1)
            r["inside our 1σ %"] = 100 * ((f[fut] >= cur.loc[fut, "Combined_lo1"]) & (f[fut] <= cur.loc[fut, "Combined_hi1"])).mean()
        rows.append(r)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\n=== Confidence by lead day (final 1σ %, ensemble spread %, scaling κ) ===")
    rows = []
    for d, g in cur.groupby("lead_d"):
        r = {"lead_d": d, "from": g["dt"].min().strftime("%d %b %H:%M")}
        for lab in ["Combined"] + [c for c in CORE if f"{c}_sigma" in g]:
            r[f"{lab} 1σ"] = pct(g[f"{lab}_sigma"].median())
            r[f"{lab} ens"] = pct(g[f"{lab}_sens"].median())
            r[f"{lab} κ"] = kappas.get(lab, {}).get(d, np.nan)
        rows.append(r)
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    cols = ["dt", "pwv_so_shifted", "Combined_med", "Combined_lo2", "Combined_lo1", "Combined_hi1", "Combined_hi2",
            "Combined_sigma", "lead_d"] + [f"P_lt_{t:g}mm" for t in THRESHOLDS_MM] + ["confidence"] + \
           [c for c in CORE if c in cur] + [f"ext:{n}" for n in EXT]
    show = cur[cols].rename(columns=lambda s: s.replace("Combined_", "").replace("ext:", "")).copy()
    show["sigma"] = pct(show["sigma"])
    show = show.rename(columns={"sigma": "sigma_pct", "pwv_so_shifted": "APEX@5200"})
    _show(show.round({c: 2 for c in show.columns if c != "dt"}))


def plot(df, now, n_cal=0, ext=(), flags=None):
    panels = ["Combined"] + [m["label"] for m in MODELS.values() if m.get("panel") and f"{m['label']}_med" in df]
    extras = [m["label"] for m in MODELS.values() if not m.get("panel") and f"{m['label']}_med" in df]
    fig, axes = plt.subplots(len(panels) + 1, 1, figsize=(13.5, 3.2 * len(panels) + 3.5), dpi=160, sharex=True,
                             gridspec_kw={"height_ratios": [1.6] + [1] * (len(panels) - 1) + [0.8]})
    colors = {"Combined": "#111111", "GFS": "#1f77b4", "ECMWF": "#ff7f0e"}
    xcol = ["#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]
    ymax = max(np.nanpercentile(df["Combined_hi2"], 97), np.nanmax(np.r_[df["pwv_so_shifted"].to_numpy(), 0]),
               max(PWV_LINES_MM, default=0) * 1.05) * 1.1
    has_obs = df["pwv_so_shifted"].notna().any()
    for ax, lab in zip(axes[:-1], panels):
        col = colors.get(lab, "#444444")
        ax.fill_between(df["dt"], df[f"{lab}_lo2"], df[f"{lab}_hi2"], color=col, alpha=0.10, lw=0, label="2σ (95.4 %)")
        ax.fill_between(df["dt"], df[f"{lab}_lo1"], df[f"{lab}_hi1"], color=col, alpha=0.24, lw=0, label="1σ (68.3 %)")
        ax.plot(df["dt"], df[f"{lab}_med"], lw=2.0, color=col, label=f"{lab} corrected")
        ax.plot(df["dt"], df[lab], "--", lw=1.0, color=col, alpha=0.7, label=f"{lab} raw")
        if lab == "Combined":
            for j, x in enumerate(extras):
                ax.plot(df["dt"], df[f"{x}_med"], lw=0.9, color=xcol[j % len(xcol)], alpha=0.8, label=f"{x} corrected")
            for j, n in enumerate(ext):
                ax.plot(df["dt"], df[f"ext:{n}"], "-", lw=1.4, color="#d62728", alpha=0.55, marker="s", ms=2.5,
                        markevery=6, label=f"{n} → 5,200 m")
        if has_obs:
            ax.plot(df["dt"], df["pwv_so_shifted"], "o-", ms=2.3, lw=1.0, color="#d62728",
                    label="APEX → 5,200 m" if not SITE_TRUTH_FILE else "site radiometer")
        for val, (c, ls) in PWV_LINES_MM.items():
            ax.axhline(val, color=c, lw=0.9, ls=ls, alpha=0.75)
            ax.text(1.002, val, f"{val:g} mm", transform=ax.get_yaxis_transform(), color=c, fontsize=7.5,
                    va="center", ha="left", clip_on=False)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("PWV at 5,200 m [mm]")
        ttl = lab if lab != "Combined" else ("Combined (" + ("all models" if flags and flags["multi"] else "GFS + ECMWF")
                                              + (", nowcast" if flags and flags["nowcast"] else "") + ")")
        ax.set_title(ttl, loc="left", fontweight="bold", fontsize=11)
        ax.legend(loc="upper right", ncol=3, fontsize=7.5, frameon=True)
    ax = axes[-1]
    for lab in panels:
        ax.plot(df["dt"], 100 * (np.exp(df[f"{lab}_sigma"]) - 1), lw=1.8, color=colors.get(lab, "#444"), label=f"{lab} 1σ")
        ax.plot(df["dt"], 100 * (np.exp(df[f"{lab}_sens"]) - 1), ":", lw=1.1, color=colors.get(lab, "#444"), alpha=0.8,
                label=f"{lab} raw ensemble spread")
    ax.set_ylabel("1σ uncertainty [%]")
    ax.set_ylim(bottom=0)
    ax.set_title("Forecast uncertainty (solid: calibrated 1σ; dotted: raw ensemble spread)", loc="left",
                 fontweight="bold", fontsize=11)
    ax.legend(loc="upper left", ncol=3, fontsize=8, frameon=True)
    span_days = (df["dt"].max() - df["dt"].min()).days
    for ax in axes:
        ax.grid(True, ls="--", alpha=0.3)
        if df["dt"].min() <= now <= df["dt"].max():
            ax.axvline(now, color="#d62728", lw=1.0, alpha=0.6)
        for d in pd.date_range(df["dt"].min().normalize(), df["dt"].max(), freq="D"):
            ax.axvline(d, color="#777777", ls=":", lw=0.7, alpha=0.5)
    if df["dt"].min() <= now <= df["dt"].max():
        axes[0].annotate("now", (now, 0), xytext=(3, 3), textcoords="offset points", color="#d62728", fontsize=8)
    if span_days > 6:
        axes[-1].xaxis.set_major_locator(mdates.DayLocator())
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axes[-1].xaxis.set_minor_locator(mdates.HourLocator(byhour=[12]))
    else:
        axes[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    axes[-1].set_xlabel(f"Local time ({TZ})", fontweight="bold")
    fig.suptitle("Simons Observatory (Cerro Toco, 5,200 m) PWV forecast"
                 + (f": calibrated on {CAL_DAYS} days of measurements" if n_cal else ": uncalibrated"), fontweight="bold")
    plt.tight_layout()
    plt.savefig("so_pwv_forecast.png")
    plt.show()


if __name__ == "__main__":
    DF, SYSTEM = run()
    WIND = RESULTS.get("wind")     # hourly wind table (also plotted in so_wind_forecast.png)
