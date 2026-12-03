"""
Photogrammetry analysis: drone attitude from the payload camera images.

Runs the IPA_flight pipeline (target tracking, PnP, drone GPS correlation,
NED yaw/pitch/roll, line-of-sight projection, Gaussian horn beam) on a pils
``Flight``, with every sensor on one time base: before IPA_flight sees them,
the drone and camera timestamps are shifted by the offsets ``flight.sync()``
finds against the payload GPS.

Results are stored per flight as versions, like the other analyses::

    flight_dir/proc/photogrammetry/
    ├── dictionary_p2.ecsv ... dictionary_p6.ecsv   (pipeline checkpoints)
    ├── dictionary_p7.ecsv                          (p6 + Gaussian beam: roll_beam, gain_beam_db, ...)
    ├── attitude_reconstruction.parquet
    ├── plots/
    └── rev_YYYYMMDD_hhmmss/                        (one per version, see pils.store:
                                                     photogrammetry_data.parquet, manifest.json)

This is the only pils module that imports IPA_flight.
"""

import copy
import datetime
import io
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from pils import store
from pils.flight import Flight
from pils.sensors.camera import normalize_camera_model

logger = logging.getLogger(__name__)

# Yaw/pitch/roll mount correction used when the camera block has no `mount_rotation_zyx_deg`
# (scipy "ZYX" [z, y, x] deg about the OpenCV camera axes): the Sony sensor is rotated +90 deg
# about the LOS, the Alvium is in the reference orientation.
DEFAULT_MOUNT_ROTATION_ZYX_DEG = {"sony": [-90.0, 0.0, 0.0], "alvium": [0.0, 0.0, 0.0]}


# ---------------------------------------------------------------------------
# PhotogrammetryConfig
# ---------------------------------------------------------------------------


class PhotogrammetryConfig:
    """Load and expose photogrammetry pipeline parameters from a YAML config file.

    Parameters
    ----------
    config_path : str | Path
        Path to the YAML configuration file containing camera intrinsics
        and IPA_flight pipeline parameters.
    camera_model : str | None
        Explicit camera model key (e.g. ``"sony"`` or ``"alvium"``).
        If ``None``, the top-level ``camera`` key of the YAML, else the single
        camera block present in the YAML.
    lens : str | int | None
        Lens focal length (e.g. ``12`` or ``"25"``, a trailing ``"mm"`` is accepted): the
        ``<camera>_camera_<lens>`` block is used (e.g. ``alvium_camera_25``). If ``None``, the
        top-level ``lens`` key of the YAML. Cameras without lens blocks use ``<camera>_camera``.

    Attributes
    ----------
    camera_model : str
        Camera the config is for, ``"sony"`` or ``"alvium"``: its calibration block is
        used, and ``Flight.add_camera_data(camera_model=...)`` loads that camera's data.
    camera_matrix : np.ndarray
        3×3 camera intrinsic matrix.
    distortion_coeffs : np.ndarray
        Distortion coefficients array.
    raw : dict
        Full parsed YAML content.
    """

    def __init__(
        self,
        config_path: str | Path,
        camera_model: str | None = None,
        lens: str | int | None = None,
    ) -> None:
        import yaml

        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        self.camera_model = camera_model
        self.lens = lens
        self.camera_block: str | None = None

        # text kept as read: stored verbatim in the version metadata (config_yaml)
        self.raw_text = self.config_path.read_text()
        self.raw = yaml.safe_load(self.raw_text)

        self._parse()

    def settings(self) -> dict[str, Any]:
        """Return the settings as used by the run (JSON-ready).

        Includes changes made after loading (e.g. finder.method forced to "constellation" by examples/photogrammetry.py).
        """

        def plain(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, np.generic):
                return v.item()
            if isinstance(v, dict):
                return {k: plain(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [plain(x) for x in v]
            return v

        return plain(
            {
                "camera_model": self.camera_model,
                "lens": self.lens,
                "camera_block": self.camera_block,
                "camera_matrix": self.camera_matrix,
                "distortion_coeffs": self.distortion_coeffs,
                "mount_rotation_zyx_deg": self.mount_rotation_zyx_deg,
                "reference_point": self.reference_point,
                "dji_base_logged": self.dji_base_logged,
                "rtk_base": self.rtk_base,
                "lever_arm_enu": self.lever_arm_enu,
                "finder": self.finder,
                "target_filter": self.target_filter,
                "pnp": self.pnp,
                "mcmc": self.mcmc,
                "drone_correlation": self.drone_correlation,
                "telescope": self.telescope,
                "polarization": self.polarization,
                "beam": self.beam,
            }
        )

    # def _parse(self) -> None:
    #     model_key = self._resolve_camera_model()
    #     cam = self.raw.get(model_key, {})
    #     if not cam:
    #         raise ValueError(
    #             f"Camera calibration block '{model_key}' not found in {self.config_path}"
    #         )
    #     self.camera_matrix = np.array(cam["camera_matrix"], dtype=np.float64)
    #     self.distortion_coeffs = np.array(cam["distortion_coeffs"], dtype=np.float64)

    #     pipeline = self.raw.get("pipeline", {})
    #     self.reference_point = np.array(pipeline["reference_point"], dtype="double")

    #     self.finder = pipeline.get("finder", {})
    #     self.pnp = pipeline.get("pnp", {})
    #     self.mcmc = pipeline.get("mcmc", {})
    #     self.drone_correlation = pipeline.get("drone_correlation", {})
    #     self.telescope = pipeline.get("telescope", {})
    #     self.polarization = pipeline.get("polarization", {})

    def _parse(self) -> None:
        self._load_camera_block(self._resolve_camera_model())
        pipeline = self.raw.get("pipeline", {})
        self.reference_point = np.array(pipeline["reference_point"], dtype="double")

        # ← ADD THIS
        raw_base = pipeline.get("dji_base_logged")
        self.dji_base_logged = (
            np.array(raw_base, dtype="double") if raw_base is not None else None
        )
        # Which DJI RTK base the drone used, as named in the CSV ("M400", "oldM600", "newM600", ...):
        # GenParamFile reads "<rtk_base>_base" / "<rtk_base>_base_broadcast". None -> old CSV format.
        self.rtk_base = pipeline.get("rtk_base")

        raw_lever_arm = pipeline.get("lever_arm_enu")
        self.lever_arm_enu = (
            np.array(raw_lever_arm, dtype="double")
            if raw_lever_arm is not None
            else None
        )

        self.finder = pipeline.get("finder", {})
        self.target_filter = pipeline.get("target_filter", {})
        self.pnp = pipeline.get("pnp", {})
        self.mcmc = pipeline.get("mcmc", {})
        self.drone_correlation = pipeline.get("drone_correlation", {})
        self.telescope = pipeline.get("telescope", {})
        self.polarization = pipeline.get("polarization", {})
        # step p7, Gaussian horn beam projected with the p6 solution (missing block -> p7 skipped)
        self.beam = pipeline.get("beam") or {}

    def _load_camera_block(self, key: str) -> None:
        cam = self.raw.get(key, {})
        if not cam:
            raise ValueError(
                f"Camera calibration block '{key}' not found in {self.config_path}"
            )
        self.camera_block = key
        self.camera_matrix = np.array(cam["camera_matrix"], dtype=np.float64)
        self.distortion_coeffs = np.array(cam["distortion_coeffs"], dtype=np.float64)
        # Mount correction for the yaw/pitch/roll (AttitudeReconstruction): scipy "ZYX" [z, y, x]
        # deg about the camera axes. Missing -> the camera's usual mount (Sony +90 deg about the LOS).
        mount = cam.get("mount_rotation_zyx_deg")
        if mount is None:
            mount = DEFAULT_MOUNT_ROTATION_ZYX_DEG.get(
                self.camera_model, [0.0, 0.0, 0.0]
            )
        self.mount_rotation_zyx_deg = np.array(mount, dtype=np.float64).reshape(3)

    @property
    def lens_auto(self) -> bool:
        """True while `lens: auto` is unresolved (run_analysis picks the lens per flight)."""
        return self.lens == "auto"

    def lens_candidates(self) -> dict:
        """{lens: (camera_matrix, distortion_coeffs)} of every `<camera>_camera_<lens>` block."""
        base = f"{self.camera_model}_camera_"
        return {
            k[len(base) :]: (
                np.array(v["camera_matrix"], dtype=np.float64),
                np.array(v["distortion_coeffs"], dtype=np.float64),
            )
            for k, v in self.raw.items()
            if k.startswith(base) and isinstance(v, dict)
        }

    def with_lens(self, lens) -> "PhotogrammetryConfig":
        """Copy of this config on the `<camera>_camera_<lens>` block.

        Changes made after loading (e.g. finder.method forced to "constellation", refine_threshold from the colour tuner) are kept.
        """
        import copy

        lens = str(lens).strip().lower().removesuffix("mm")
        key = f"{self.camera_model}_camera_{lens}"
        if key not in self.raw:
            raise ValueError(f"No calibration block {key!r} in {self.config_path}")
        new = copy.deepcopy(self)
        new.lens = lens
        new._load_camera_block(key)
        return new

    def _resolve_camera_model(self) -> str:
        model = normalize_camera_model(self.camera_model) or self._camera_in_yaml(
            self.raw
        )
        if model is None:
            raise ValueError(
                f"{self.config_path} contains multiple camera calibrations and no `camera` key. "
                "Add `camera: sony` / `camera: alvium` to it or pass camera_model= to PhotogrammetryConfig."
            )
        self.camera_model = model

        # Lens: lens= argument, else the top-level `lens` key. Block `<model>_camera_<lens>`
        # (e.g. alvium_camera_25) if present, else the lens-less `<model>_camera` (e.g. sony_camera).
        if self.lens is None and self.raw.get("lens") is not None:
            self.lens = self.raw["lens"]
        lens = (
            None
            if self.lens is None
            else str(self.lens).strip().lower().removesuffix("mm")
        )
        self.lens = lens
        base = f"{model}_camera"
        lens_blocks = sorted(k for k in self.raw if k.startswith(f"{base}_"))
        if lens == "auto":
            if (
                lens_blocks
            ):  # placeholder block until run_analysis picks the lens (with_lens)
                key = lens_blocks[0]
                self.camera_block = key
                return key
            self.lens = lens = (
                None  # camera without lens blocks (sony): nothing to choose
            )
        if lens is not None and f"{base}_{lens}" in self.raw:
            key = f"{base}_{lens}"
        elif base in self.raw:
            key = base
        elif lens is None and lens_blocks:
            raise ValueError(
                f"{self.config_path} has lens-specific blocks {lens_blocks} for camera {model!r}: "
                "set the top-level `lens` key or pass lens= / --lens."
            )
        else:
            raise ValueError(
                f"No calibration block for camera {model!r}, lens {lens!r} in {self.config_path} "
                f"(available: {lens_blocks or 'none'})."
            )
        self.camera_block = key
        return key

    @staticmethod
    def _camera_in_yaml(raw: dict) -> str | None:
        """Return the top-level ``camera`` key, else the single ``*_camera`` block, else None."""
        if raw.get("camera"):
            return normalize_camera_model(raw["camera"])
        camera_keys = [k for k in raw if k.endswith("_camera")]
        return normalize_camera_model(camera_keys[0]) if len(camera_keys) == 1 else None

    @staticmethod
    def camera_of(config_path: str | Path) -> str | None:
        """Camera a config file is for (``camera`` key or single camera block), None if it doesn't say."""
        import yaml

        with open(config_path) as f:
            return PhotogrammetryConfig._camera_in_yaml(yaml.safe_load(f) or {})

    def __repr__(self) -> str:
        """Return a short description of the config."""
        return (
            f"PhotogrammetryConfig(config={self.config_path}, camera={self.camera_model}, "
            f"block={self.camera_block}, "
            f"camera_matrix={self.camera_matrix.shape})"
        )


def load_flight_camera(
    flight: Flight,
    camera_model: str | None = None,
    images_dir: str | Path | None = None,
):
    """Load the flight's camera for the pipeline and return its ``Camera`` object.

    ``camera_model`` (usually ``PhotogrammetryConfig.camera_model``, config key ``camera``):
    ``"sony"`` loads the ``.mp4`` of aux/camera; ``"alvium"`` the image sequence, converting the
    recorded aux/camera/frame_*.raw to proc/images/frame_*.png first if there are no png yet;
    None: Sony if there is an ``.mp4``, else Alvium.
    ``images_dir``: where the Alvium png are (written to / read from); None = proc/images.
    """
    camera_model = normalize_camera_model(camera_model)
    aux = Path(flight.flight_info["aux_data_folder_path"])
    cam_dir = aux / "camera"
    has_mp4 = cam_dir.is_dir() and any(
        p.suffix.lower() == ".mp4" for p in cam_dir.iterdir()
    )
    if cam_dir.is_dir() and (
        camera_model == "alvium" or (camera_model is None and not has_mp4)
    ):
        from IPA_flight.IPA_flight.utils import convert_alvium_raw_frames

        out_dir = (
            Path(images_dir)
            if images_dir is not None
            else aux.parent / "proc" / "images"
        )
        convert_alvium_raw_frames(cam_dir, out_dir)  # no-op if the png exist
    flight.add_camera_data(
        use_photogrammetry=False, camera_model=camera_model, images_dir=images_dir
    )
    return flight.raw_data.payload_data.camera_obj


@dataclass
class PhotogrammetryVersion:
    """Photogrammetry analysis version container.

    Parameters
    ----------
    version_name : str
        Name identifier for this version (``rev_YYYYMMDD_HHMMSS``).
    photogrammetry_data : pl.DataFrame
        Merged pipeline result (steps p2-p7), one row per frame x telescope.
    metadata : dict[str, Any]
        Config, targets CSV, sync offsets and run options.
    beam_bock : pl.DataFrame | None
        Steps p6 + p7 run on the BOCK EKF attitude (IMU rate, one row per EKF state x telescope),
        when the run had ``use_bock`` and the flight a BOCK version; None otherwise.
    """

    version_name: str
    photogrammetry_data: pl.DataFrame
    metadata: dict[str, Any]
    beam_bock: pl.DataFrame | None = None


class PhotogrammetryAnalysis:
    """Photogrammetry attitude reconstruction for one flight (IPA_flight pipeline).

    Examples
    --------
    >>> flight = Flight(flight_info)
    >>> flight.add_drone_data()
    >>> cfg = PhotogrammetryConfig(cfg_yaml)          # `camera: sony | alvium` in the YAML
    >>> load_flight_camera(flight, cfg.camera_model)  # Sony .mp4, or Alvium .raw -> png + images
    >>> photo = PhotogrammetryAnalysis(flight)
    >>> version = photo.run_analysis(csv_file=targets_csv, config=cfg)
    >>> version.photogrammetry_data.head()
    >>> # later, without re-running anything
    >>> PhotogrammetryAnalysis(flight).get_latest_version()
    """

    def __init__(self, flight: Flight) -> None:
        if not isinstance(flight, Flight):
            raise TypeError(
                f"Expected Flight object, got {type(flight).__name__}. "
                "PhotogrammetryAnalysis requires a Flight object."
            )
        if flight.flight_path is None:
            raise ValueError("Flight object must have a valid flight_path attribute.")

        flight_path = Path(flight.flight_path)
        if not flight_path.exists() or not flight_path.is_dir():
            raise ValueError(
                f"flight_path must be an existing directory. Got: {flight_path}"
            )

        self.flight = flight
        self.flight_path = flight_path
        self.photogrammetry_dir = self.flight_path / "proc" / "photogrammetry"

        logger.info(
            f"Initialized photogrammetry analysis for flight: {self.flight_path}"
        )

    # ------------------------------------------------------------------
    # Time base (pils synchronizer)
    # ------------------------------------------------------------------

    def _synced_inputs(self, use_sync: bool = True):
        """Flight and camera with the drone, Litchi, camera and inclinometer tables on the payload GPS clock.

        As ``flight.sync(common_time=False)`` gives them.

        The tables are not resampled (IPA_flight needs every drone fix and each
        camera frame's own timestamp), only their time is shifted -- and, when the
        payload computer's clock stepped while recording, the payload tables
        (Alvium frames, inclinometer) are first put on its clock after the last
        step, as the synchronizer does. The drone table is the drone GPS of the
        sync: the .DAT (RTK where it has a solution), else LAGER's telemetry
        (Matrice 400), else the flight record; its position is in ``lat_deg``,
        ``lon_deg``, ``h_ell_m``. The Flight passed in is not modified: shifted
        copies are returned.

        Returns
        -------
        (Flight, Camera, dict)
            Aligned flight, its aligned camera, and the offsets applied (s, each
            to the payload GPS clock: ``drone``, ``litchi``, ``camera``,
            ``inclinometer``).
        """
        flight = self.flight
        camera = flight.raw_data.payload_data.camera_obj
        if not use_sync:
            return flight, camera, {}

        payload = flight.raw_data.payload_data
        for sensor in ("gps", "inclinometer"):
            if sensor not in payload:
                try:
                    flight.add_sensor_data(sensor)
                except Exception as e:  # inclinometer is optional for the sync
                    logger.warning(f"Could not load payload {sensor} for the sync: {e}")

        # The original tables shifted (common_time=False), on a copy: the flight's
        # own sync_data (e.g. resampled by the user) is left as it is
        aligned = copy.copy(flight)
        synced = aligned.sync(common_time=False)
        offsets = aligned.sync_offsets or {}
        if "drone" not in synced or "drone_gps" not in offsets:
            raise RuntimeError(
                "flight.sync() found no drone GPS offset against the payload GPS "
                "(the drone and payload GPS tracks don't overlap in time -- e.g. a DJI "
                ".DAT whose clock was never set). Fix the drone clock first, or pass "
                "use_sync=False to keep the timestamps as they are."
            )
        if aligned.sync_reference != "payload_gps":
            logger.warning(
                "The payload GPS is not the sync reference (%s): times are on the "
                "drone GPS clock",
                aligned.sync_reference,
            )
        litchi_dt = float(offsets.get("litchi_gps", 0.0))
        applied = {
            "drone": float(offsets["drone_gps"]),
            "litchi": litchi_dt,
            # camera and inclinometer offsets are relative to Litchi
            "camera": float(offsets.get("camera", 0.0)) + litchi_dt,
            "inclinometer": float(offsets.get("inclinometer", 0.0)) + litchi_dt,
        }
        if aligned.sync_payload_clock_steps:
            applied["payload_clock_steps"] = aligned.sync_payload_clock_steps
        logger.info(f"Sync offsets applied (s): {applied}")

        def with_datetime(table: pl.DataFrame) -> pl.DataFrame:
            # `datetime` = the shifted `timestamp` (the sync only shifts `timestamp`)
            return table.with_columns(
                pl.from_epoch(
                    (pl.col("timestamp") * 1e6).round().cast(pl.Int64), time_unit="us"
                )
                .dt.replace_time_zone("UTC")
                .alias("datetime")
            )

        dd = flight.raw_data.drone_data
        drone = with_datetime(synced["drone"])
        # Telemetry (Matrice 400) carries each position forward until the receiver's
        # next epoch (RTK 5 Hz in rows at ~1 kHz): keep the row where a position first
        # appears, as pils.drones.sources.telemetry_positions does -- interpolating
        # the held values would lag the drone by up to one epoch
        held = (
            (pl.col("lat_deg") == pl.col("lat_deg").shift())
            & (pl.col("lon_deg") == pl.col("lon_deg").shift())
            & (pl.col("h_ell_m") == pl.col("h_ell_m").shift())
        )
        drone = drone.sort("timestamp").filter(~held.fill_null(False))
        litchi = with_datetime(synced["litchi"]) if "litchi" in synced else dd.litchi

        camera = copy.copy(camera)
        table, model = camera.data
        if "camera" in synced:
            # Same rows and columns as the loaded table (camera_obj keeps the
            # loader's names): only the time is taken from the sync
            shifted = synced["camera"]["timestamp"]
            if table is not None and table.height == shifted.len():
                table = table.with_columns(shifted.alias("timestamp"))
        elif table is not None and table.height > 0 and "timestamp" in table.columns:
            table = table.with_columns(pl.col("timestamp") + applied["camera"])
        camera.data = (table, model)
        if camera.tstart is not None:
            camera.tstart = camera.tstart + datetime.timedelta(
                seconds=applied["camera"]
            )

        aligned.raw_data = copy.copy(flight.raw_data)
        aligned.raw_data.drone_data = copy.copy(dd)
        aligned.raw_data.drone_data.drone = drone
        aligned.raw_data.drone_data.litchi = litchi
        aligned.raw_data.payload_data = copy.copy(flight.raw_data.payload_data)
        aligned.raw_data.payload_data.camera_obj = camera
        if "inclinometer" in synced and isinstance(payload["inclinometer"], dict):
            # The IMX5 INS (the finder's attitude prior) on the payload GPS clock
            incl = dict(payload["inclinometer"])
            incl["ins"] = with_datetime(synced["inclinometer"])
            aligned.raw_data.payload_data.inclinometer = incl
        return aligned, camera, applied

    # ------------------------------------------------------------------
    # Internal: DataHandler wrapper builder
    # ------------------------------------------------------------------

    @staticmethod
    def _build_dh_wrapper(flight, camera_obj) -> SimpleNamespace:
        """Build the SimpleNamespace DataHandler wrapper that IPA_flight expects.

        Normalises drone and litchi DataFrames (polars → pandas, tz-naive
        datetimes) and wraps everything into a lightweight namespace that
        exposes ``dh.camera``, ``dh.raw_data``, and ``dh.flight_info``.
        """
        raw_data_attr = getattr(flight, "raw_data", None)

        if raw_data_attr is not None and hasattr(raw_data_attr, "drone_data"):
            drone_data_attr = raw_data_attr.drone_data

            # ── drone DataFrame ───────────────────────────────────────
            drone_df = getattr(drone_data_attr, "drone", None)
            try:
                if isinstance(drone_df, pl.DataFrame):
                    drone_df = drone_df.to_pandas()
            except Exception:
                pass

            # Normalise datetime to tz-naive pandas Timestamp
            try:
                if isinstance(drone_df, pd.DataFrame):
                    if "datetime" in drone_df.columns:
                        drone_df["datetime"] = pd.to_datetime(
                            drone_df["datetime"], errors="coerce", utc=True
                        )
                    elif "timestamp" in drone_df.columns:
                        drone_df["datetime"] = pd.to_datetime(
                            drone_df["timestamp"], unit="s", errors="coerce", utc=True
                        )
                    if "datetime" in drone_df.columns:
                        try:
                            drone_df["datetime"] = drone_df["datetime"].dt.tz_convert(
                                None
                            )
                        except Exception:
                            drone_df["datetime"] = drone_df["datetime"].dt.tz_localize(
                                None
                            )
            except Exception:
                pass

            # ── litchi DataFrame ──────────────────────────────────────
            litchi_raw = getattr(drone_data_attr, "litchi", None)
            litchi_df = None

            if litchi_raw is not None:
                try:
                    if isinstance(litchi_raw, (pl.DataFrame, pl.Series)):
                        litchi_df = litchi_raw.to_pandas()
                except Exception:
                    pass

                if litchi_df is None:
                    if isinstance(litchi_raw, pd.DataFrame):
                        litchi_df = litchi_raw
                    elif isinstance(litchi_raw, pd.Series):
                        litchi_df = litchi_raw.to_frame()
                    else:
                        try:
                            litchi_df = pd.DataFrame(litchi_raw)
                        except Exception:
                            litchi_df = pd.DataFrame()

                try:
                    if (
                        isinstance(litchi_df, pd.DataFrame)
                        and "datetime" in litchi_df.columns
                    ):
                        litchi_df["datetime"] = pd.to_datetime(
                            litchi_df["datetime"], errors="coerce", utc=True
                        )
                        try:
                            litchi_df["datetime"] = litchi_df["datetime"].dt.tz_convert(
                                None
                            )
                        except Exception:
                            litchi_df["datetime"] = litchi_df[
                                "datetime"
                            ].dt.tz_localize(None)
                except Exception:
                    pass

            litchi_obj = SimpleNamespace(data=litchi_df)
            drone_ns = SimpleNamespace(drone=drone_df, litchi=litchi_obj)
            raw_ns = SimpleNamespace(
                drone_data=drone_ns,
                payload_data=getattr(raw_data_attr, "payload_data", None),
            )
        else:
            raw_ns = raw_data_attr

        return SimpleNamespace(
            camera=camera_obj,
            raw_data=raw_ns,
            flight_info=getattr(flight, "flight_info", None),
        )

    # ------------------------------------------------------------------
    # Multi-flight entry point
    # ------------------------------------------------------------------

    @staticmethod
    def run_multi_flights(
        flights: list,
        csv_file: str | Path,
        config: "PhotogrammetryConfig",
        output_dir: str | Path,
        start_from_dict: str | Path | None = None,
        target_indices: list[int] | None = None,
        mcmc_solution: bool = False,
    ) -> pl.DataFrame:
        """Run the full pipeline across multiple flights.

        Step p2 (TargetFinder) is executed **once** across all videos using
        ``finderSequentialMultiVideo``, so the user only needs to click targets
        on the first video; subsequent videos are aligned automatically via ORB.

        Both ``tg_by_hand="click_with_tel"`` and ``tg_by_hand="click"`` are
        handled: either way a reference frame is stored after the first video
        so that ORB alignment works for all subsequent ones.

        Steps p3–p6 run independently per flight so outputs land in separate
        per-flight subfolders under ``output_dir``.

        Parameters
        ----------
        flights : list of Flight
            All flights for the campaign, in chronological order.
        csv_file : str | Path
            CSV with geodetic targets and telescope positions.
        config : PhotogrammetryConfig
            Loaded config carrying camera intrinsics and pipeline parameters.
        output_dir : str | Path
            Root output directory; per-flight subfolders are created automatically.
        start_from_dict : str | Path | None
            Path to an intermediate ``.ecsv`` to resume from mid-pipeline.
            When set, step p2 is skipped entirely (targets loaded from file).

        Returns
        -------
        pl.DataFrame
            Concatenated final results across all flights with an extra
            ``flight_idx`` column.
        """
        from IPA_flight.IPA_flight.finder import TargetFinder
        from IPA_flight.IPA_flight.genParamFile import GenParamFile

        output_dir = Path(output_dir)

        # The constellation finder has no cross-video initialisation to share
        # (finderSequentialMultiVideo is sequential-only): every flight is
        # independent, so run them one by one and stack the stored results.
        if config.finder.get("method") == "constellation":
            summary = PhotogrammetryAnalysis.run_batch(
                flights,
                csv_file,
                config,
                output_dir=output_dir,
                start_from_dict=start_from_dict,
                target_indices=target_indices,
                mcmc_solution=mcmc_solution,
            )
            results = [
                pl.read_parquet(
                    Path(r.output_dir) / "attitude_reconstruction.parquet"
                ).with_columns(pl.lit(i).alias("flight_idx"))
                for i, r in summary.iterrows()
                if r.status == "ok"
            ]
            return (
                pl.concat(results, how="diagonal_relaxed")
                if results
                else pl.DataFrame()
            )

        # ── 1. Prepare all flights: drone + camera data ────────────────────
        wrappers = []  # dh_wrapper per valid flight
        valid_flights = []  # (original_index, flight, camera_obj)

        for i, flight in enumerate(flights):
            print(
                f"\n{'=' * 60}\n  Preparing flight {i + 1}/{len(flights)}\n{'=' * 60}"
            )

            try:
                flight.add_drone_data()
            except Exception as e:
                print(f"[SKIP] Flight {i + 1}: drone data failed: {e}")
                continue

            try:
                camera_obj = load_flight_camera(flight, config.camera_model)
            except Exception as e:
                print(f"[SKIP] Flight {i + 1}: camera data failed: {e}")
                continue

            wrappers.append(
                PhotogrammetryAnalysis._build_dh_wrapper(flight, camera_obj)
            )
            valid_flights.append((i, flight, camera_obj))

        if not wrappers:
            print("No valid flights could be prepared — aborting.")
            return pl.DataFrame()

        # ── 2. Build TargetFinder from first valid flight's params ─────────
        first_flight = valid_flights[0][1]
        if getattr(config, "lens_auto", False):
            raise ValueError(
                "lens: auto is resolved per flight (run_analysis); the multi-video tracking uses one "
                "camera matrix for every video -- set `lens` (or lens=) for this run."
            )
        # params = GenParamFile.GeoPlot(
        #     csv_file=str(csv_file),
        #     reference_point=config.reference_point,
        #     flight=first_flight,
        #     dji_base_logged=config.dji_base_logged
        # )

        # AFTER
        params = GenParamFile.GeoPlot(
            csv_file=str(csv_file),
            reference_point=config.reference_point,
            flight=first_flight,  # ← fix 1: use first_flight
            dji_base_logged=getattr(config, "dji_base_logged", None),
            rtk_base=PhotogrammetryAnalysis._resolve_rtk_base(
                config, first_flight, csv_file
            )[0],
        )

        geodetic_targets_filtered = (
            [params["geodetic_targets"][i] for i in target_indices]
            if target_indices is not None
            else params["geodetic_targets"]
        )

        target_finder = TargetFinder(
            wrappers[0],
            geodetic_targets_filtered,  # ← fix 2: filtered list
            params["geodetic_tel_positions"],
            params["image_tel_positions"],
            config.camera_matrix,
            config.distortion_coeffs,
            params["reference_point"],
            params["video_code"],
        )

        # ── 3. Run multi-video tracking (step p2) ─────────────────────────
        # Strip tg_by_hand from finder kwargs — finderSequentialMultiVideo
        # takes it as a dedicated argument.
        finder_kwargs = {k: v for k, v in config.finder.items() if k != "tg_by_hand"}
        tg_by_hand = config.finder.get("tg_by_hand", "click_with_tel")

        if start_from_dict:
            # Resume path: skip tracking, load targets from file
            print(f"\n⏭  Resuming from {start_from_dict} — skipping step p2.")
            all_targets_df = None  # signal to per-flight steps to load from file
        else:
            print(
                f"\n🎬 Running finderSequentialMultiVideo across {len(wrappers)} video(s) "
                f"[mode: {tg_by_hand}] …"
            )
            all_targets_df = target_finder.finderSequentialMultiVideo(
                video_list=wrappers,
                tg_by_hand=tg_by_hand,
                **finder_kwargs,
            )

        # ── 4. Run remaining pipeline steps per flight ─────────────────────
        all_results = []

        for list_idx, (orig_idx, flight, _camera_obj) in enumerate(valid_flights):
            print(
                f"\n{'=' * 60}\n  Pipeline steps p3–p6: flight {orig_idx + 1}\n{'=' * 60}"
            )

            # Slice this flight's tracking rows out of the combined DataFrame
            if all_targets_df is not None:
                flight_targets = all_targets_df[
                    all_targets_df["video_idx"] == list_idx
                ].drop(columns=["video_idx"])
            else:
                flight_targets = None  # run_photogrammetry will use start_from_dict

            try:
                result = PhotogrammetryAnalysis(flight).run_analysis(
                    csv_file=csv_file,
                    config=config,
                    output_dir=output_dir,
                    check_results=None,
                    start_from_dict=start_from_dict,
                    precomputed_targets=flight_targets,
                    mcmc_solution=mcmc_solution,
                    target_indices=target_indices,
                )
                result = result.photogrammetry_data.with_columns(
                    [pl.lit(orig_idx).alias("flight_idx")]
                )
                all_results.append(result)
            except Exception as e:
                print(f"[SKIP] Flight {orig_idx + 1} pipeline steps failed: {e}")
                continue

        if not all_results:
            return pl.DataFrame()

        return pl.concat(all_results, how="vertical")

    # ------------------------------------------------------------------
    # Unattended batch (constellation finder, one flight at a time)
    # ------------------------------------------------------------------

    @staticmethod
    def run_batch(
        flights: list,
        csv_file: str | Path,
        configs,
        data_root: str | Path = "/data/POLOCALC/",
        output_dir: str | Path | None = None,
        use_sync: bool = True,
        skip_existing: bool = False,
        plots: bool = True,
        save_data: bool = True,
        summary_csv: str | Path | None = None,
        **run_kwargs,
    ) -> pd.DataFrame:
        """Run the pipeline on many flights without any interaction.

        Each flight is processed on its own (drone, camera, payload GPS + IMX5, sync,
        p2-p6) with ``finder.method`` forced to ``"constellation"`` -- the only finder
        that needs no clicks. Plots are written to files (Agg backend), never shown;
        a flight that fails is logged in the summary and the batch goes on.

        Parameters
        ----------
        flights : list
            Flight names (looked up under ``data_root``), flight_info dicts or Flight objects.
        csv_file : str | Path
            Geodetic targets + telescopes CSV.
        configs : str | Path | PhotogrammetryConfig | dict
            One config for every flight (its ``camera`` key picks the camera loaded, Alvium
            .raw converted to png if needed), or ``{"sony": ..., "alvium": ...}`` to pick
            the config by the camera each flight was recorded with (Sony if it has an .mp4).
            The camera block of the config is always the flight's camera.
        data_root : str | Path
            Root of the data tree, for flight names.
        output_dir : str | Path | None
            As in `run_analysis` (None: ``<flight>/proc/photogrammetry/``).
        use_sync : bool
            As in `run_analysis`.
        skip_existing : bool
            Skip flights that already have a stored version in ``photogrammetry_solution.h5``.
        plots : bool
            Write the diagnostic plots of every step (``<output>/plots/``).
        save_data : bool
            Store each result as a new version (``photogrammetry_solution.h5``).
        summary_csv : str | Path | None
            Optional path for the summary table.
        **run_kwargs
            Forwarded to `run_analysis` (``start_from_dict``, ``target_indices``, ``mcmc_solution``).

        Returns
        -------
        pd.DataFrame
            One row per flight: flight_name, camera, status (ok / failed / skipped),
            n_frames, median_projection_error, sync_offsets_s, version, output_dir,
            error, elapsed_s.
        """
        import gc
        import time
        import traceback
        import warnings

        import matplotlib
        import matplotlib.pyplot as plt

        from pils.loader.path import PathLoader

        def config_path_for(camera_model):
            c = configs.get(camera_model) if isinstance(configs, dict) else configs
            if c is None:
                raise ValueError(
                    f"No config given for camera {camera_model!r} "
                    f"(configs has {sorted(configs)})"
                )
            return c.config_path if isinstance(c, PhotogrammetryConfig) else Path(c)

        if isinstance(configs, dict):
            wanted_camera = None  # each flight's own camera, then its config
        elif isinstance(configs, PhotogrammetryConfig):
            wanted_camera = configs.camera_model
        else:
            wanted_camera = PhotogrammetryConfig.camera_of(configs)

        run_kwargs.setdefault("remove_by_eye", False)
        loader = PathLoader(str(data_root))
        rows = []
        prev_backend = matplotlib.get_backend()
        plt.switch_backend("Agg")
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*non-interactive.*")
                for n, item in enumerate(flights, 1):
                    t0 = time.time()
                    row = dict(
                        flight_name=str(item),
                        camera=None,
                        status="failed",
                        n_frames=0,
                        median_projection_error=np.nan,
                        sync_offsets_s=None,
                        version=None,
                        output_dir=None,
                        error=None,
                    )
                    camera_obj = None
                    try:
                        if isinstance(item, Flight):
                            flight = item
                        else:
                            info = (
                                loader.load_single_flight(flight_name=item)
                                if isinstance(item, str)
                                else item
                            )
                            if info is None:
                                raise FileNotFoundError(
                                    f"Flight {item!r} not found under {data_root}"
                                )
                            flight = Flight(info)
                        row["flight_name"] = (
                            flight.flight_info.get("flight_name")
                            or Path(flight.flight_path).name
                        )
                        print(
                            f"\n{'=' * 60}\n  [{n}/{len(flights)}] {row['flight_name']}\n{'=' * 60}"
                        )

                        photo = PhotogrammetryAnalysis(flight)
                        if (
                            skip_existing
                            and output_dir is None
                            and photo.list_versions()
                        ):
                            row.update(
                                status="skipped", error="already has a stored version"
                            )
                            print("⏭  already processed -- skipped")
                            continue

                        flight.add_drone_data()
                        # one config: its `camera` picks the camera; {"sony": .., "alvium": ..}: the flight's
                        camera_obj = load_flight_camera(flight, wanted_camera)
                        for sensor in ("gps", "inclinometer"):
                            try:
                                flight.add_sensor_data(sensor)
                            except Exception as e:
                                logger.warning(
                                    f"{row['flight_name']}: payload {sensor} not loaded: {e}"
                                )

                        camera_model = camera_obj.data[1]
                        row["camera"] = camera_model
                        cfg = PhotogrammetryConfig(
                            config_path_for(camera_model), camera_model=camera_model
                        )
                        if cfg.finder.get("method") != "constellation":
                            print(
                                f"ℹ  {cfg.config_path.name}: finder.method "
                                f"{cfg.finder.get('method')!r} -> 'constellation' (no clicks)"
                            )
                        cfg.finder = {**cfg.finder, "method": "constellation"}

                        version = photo.run_analysis(
                            csv_file=csv_file,
                            config=cfg,
                            output_dir=output_dir,
                            check_results=None if plots else False,
                            use_sync=use_sync,
                            save_data=save_data,
                            **run_kwargs,
                        )
                        res = version.photogrammetry_data
                        pe = (
                            res["projection_error"].drop_nulls().drop_nans()
                            if "projection_error" in res.columns
                            else None
                        )
                        row.update(
                            status="ok",
                            n_frames=int(res["frame"].n_unique()),
                            median_projection_error=float(pe.median())
                            if pe is not None and len(pe)
                            else np.nan,
                            sync_offsets_s=version.metadata.get("sync_offsets_s"),
                            version=version.version_name,
                            output_dir=version.metadata.get("output_dir"),
                        )
                        print(
                            f"✅ {row['flight_name']}: {row['n_frames']} frames, median projection "
                            f"error {row['median_projection_error']:.2f} px"
                        )
                    except Exception as e:
                        row["error"] = f"{type(e).__name__}: {e}"
                        logger.error(
                            f"{row['flight_name']} failed:\n{traceback.format_exc()}"
                        )
                        print(f"❌ {row['flight_name']}: {row['error']}")
                    finally:
                        row["elapsed_s"] = round(time.time() - t0, 1)
                        rows.append(row)
                        if camera_obj is not None:
                            camera_obj.release()
                        plt.close("all")
                        gc.collect()
        finally:
            plt.switch_backend(prev_backend)

        summary = pd.DataFrame(rows)
        if summary_csv:
            summary.to_csv(summary_csv, index=False)
        counts = summary["status"].value_counts().to_dict()
        print(f"\n🏁 Batch done: {counts}")
        return summary

    # ------------------------------------------------------------------
    # Single-flight photogrammetry pipeline
    # ------------------------------------------------------------------

    def run_analysis(
        self,
        csv_file: str | Path,
        config: "PhotogrammetryConfig",
        output_dir: str | Path | None = None,
        gps_offset: list[float] | None = None,
        check_results: str | Path | None = None,
        start_from_dict: str | Path | None = None,
        precomputed_targets=None,
        target_indices: list[int] | None = None,
        mcmc_solution: bool = False,
        remove_by_eye: bool = True,
        use_sync: bool = True,
        save_data: bool = True,
        use_bock: bool | None = None,
    ) -> PhotogrammetryVersion:
        """Run the full IPA_flight photogrammetry pipeline for a single flight.

        Parameters
        ----------
        csv_file : str | Path
            Path to CSV with geodetic targets and telescope positions.
        config : PhotogrammetryConfig
            Loaded config carrying camera intrinsics and pipeline parameters.
        output_dir : str | Path | None
            None (default): ``<flight>/proc/photogrammetry/``. Otherwise the day folder of a campaign
            layout elsewhere (e.g. a copy on another drive): results go to
            ``<output_dir>/<flight_name>/proc/photogrammetry/``, the version file
            (``photogrammetry_solution.h5``) included -- nothing is written in the flight's own folder.
        gps_offset : list[float] | None
            Optional RTK base correction ``[dlat, dlon, dalt]`` in geodetic
            degrees/metres (surveyed base minus DJI-logged base), added to
            the drone's raw lat/lon/alt before ENU conversion. Normally left
            as ``None`` -- it is computed from the CSV's logged vs. surveyed
            base rows and passed in automatically via ``params["gps_offset"]``
            (see ``GenParamFile.GeoPlot``); it is NOT an ENU-metres offset.
        check_results : str | Path | None
            If set, diagnostic plots are saved here.
            Defaults to ``<results folder>/plots/``.
        start_from_dict : str | Path | None
            Path to an intermediate ``.ecsv`` to resume from mid-pipeline.
        precomputed_targets : pd.DataFrame | pl.DataFrame | None
            When supplied by ``run_photogrammetry_multi_flights``, step p2
            (TargetFinder) is skipped and this DataFrame is used directly.
        remove_by_eye : bool
            When resuming from ``dictionary_p2.ecsv`` (``start_from_dict``
            pointing at it), pop up an interactive scatter of the last
            tracked frame after automated filtering runs, so any target
            none of ``filter_mixed_targets`` / ``filter_erratic_targets`` /
            ``filter_bad_detections`` caught (e.g. a track that smoothly,
            consistently latched onto the wrong-but-nearby blob the whole
            video) can be dropped by eye -- see
            ``TargetFinder.remove_targets_by_eye``. Set ``False`` for
            unattended/batch resumes. No effect on a fresh (non-resumed) run.
        use_sync : bool
            Shift the drone and camera timestamps onto the payload GPS clock
            with ``flight.sync()`` (loads the payload gps/inclinometer if needed)
            before running. False keeps each sensor's own timestamps.
        save_data : bool
            Store the result as a new version in ``photogrammetry_solution.h5``.
        use_bock : bool | None
            Also run p6 + p7 on the BOCK EKF attitude of the flight (``beam.bock_version``, null = latest),
            converted to the p5 format by ``pils.utils.bock_beam.bock_ekf_to_p5``: an IMU-rate beam projection
            (``dictionary_p5_bock/p6_bock/p7_bock.ecsv``, ``version.beam_bock``). Skipped with a warning when
            the flight has no BOCK version. None -> config ``beam.use_bock`` (default False).

        Returns
        -------
        PhotogrammetryVersion
            Final merged photogrammetry result (``.photogrammetry_data``) + metadata.
        """
        from IPA_flight.IPA_flight.attitude import AttitudeReconstruction
        from IPA_flight.IPA_flight.beam import GaussianBeam
        from IPA_flight.IPA_flight.drone import DroneData as IPADroneData

        # from IPA_flight.IPA_flight.telescope import ConcerningTelescope
        from IPA_flight.IPA_flight.genParamFile import GenParamFile
        from IPA_flight.IPA_flight.polAng import PolarizationAngle
        from IPA_flight.IPA_flight.utils import (
            draw_results_on_last_frame,
            load_dictionary,
            plot_attitude,
            plot_beam_projection,
            plot_drone_gps_alignment,
            plot_targets_coordinates,
            plot_telescope_attitude,
            plot_telescope_pointing,
            save_intermediate_results,
        )

        # ── Time base: drone + camera shifted onto the payload GPS clock ───
        flight, camera, sync_offsets = self._synced_inputs(use_sync)
        loaded_camera = camera.data[1] if camera is not None and camera.data else None
        if loaded_camera is not None and loaded_camera != getattr(
            config, "camera_model", loaded_camera
        ):
            raise ValueError(
                f"The flight's camera is {loaded_camera!r} but the config is for {config.camera_model!r}: "
                f"load it with load_flight_camera(flight, {config.camera_model!r}) "
                "(or Flight.add_camera_data(camera_model=...)) before run_analysis."
            )

        # ── Per-flight output subfolder ────────────────────────────────────
        flight_name = (
            flight.metadata.get("flight_name")
            or Path(flight.flight_info["drone_data_folder_path"]).parent.name
        )
        if output_dir is None:
            output_dir = self.photogrammetry_dir
        else:
            # <output_dir> = day folder of the campaign layout: <day>/<flight>/proc/photogrammetry, and the
            # version file there too (get_latest_version / list_versions of this object then read it back)
            output_dir = Path(output_dir) / flight_name / "proc" / "photogrammetry"
            self.photogrammetry_dir = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Photogrammetry output dir: {output_dir}")

        if check_results is None:
            check_results = output_dir / "plots"

        # ── rtk_base / lens "auto" -> resolved for this flight (per-flight copy of the config) ──
        config, auto_report = self._resolve_auto(
            config, flight, camera, sync_offsets, csv_file, use_sync
        )

        # ── Parse targets from CSV ─────────────────────────────────────────
        params = self._geo_params(config, flight, csv_file)
        if target_indices is not None:
            params["geodetic_targets"] = [
                params["geodetic_targets"][i] for i in target_indices
            ]
            if params.get("target_colors") is not None:
                params["target_colors"] = [
                    params["target_colors"][i] for i in target_indices
                ]

            # if "image_tel_positions" in params:
            #     params["image_tel_positions"] = [
            #         params["image_tel_positions"][i]
            #         for i in target_indices
            #     ]

        gps_offset = params["gps_offset"]

        # ── Build IPA_flight modules ───────────────────────────────────────
        target_finder = self._build_target_finder(
            config, flight, camera, sync_offsets, params, use_sync
        )

        attitude_reconstruction = AttitudeReconstruction(
            config.camera_matrix,
            config.distortion_coeffs,
            mount_rotation_zyx_deg=config.mount_rotation_zyx_deg,
        )

        drone_data = IPADroneData(flight, params["reference_point"])

        polarization_angle = PolarizationAngle(
            params["geodetic_tel_positions"][0],
            params["reference_point"],
        )

        tel_names = config.telescope.get(
            "tel_names", ["SATp1", "SATp2", "SATp3", "CLASS1", "CLASS2"]
        )

        # telescope = ConcerningTelescope(
        #     params["geodetic_tel_positions"],
        #     params["reference_point"],
        #     tel_names=tel_names,
        # )

        # ── Pipeline step definitions ──────────────────────────────────────
        # Step p2 uses precomputed_targets when supplied (multi-flight path),
        # otherwise falls through to finderSequential (single-flight path).
        def _step_p2(_prev):
            if precomputed_targets is not None:
                logger.info("Step p2: using precomputed targets from multi-flight run.")
                return self._ensure_polars(precomputed_targets)
            return target_finder.finderSequential(**config.finder)

        if mcmc_solution:
            print("\n⚠️  Using MCMC solution for step p3 (this may be very slow) …")

            def p3_step(prev):
                return attitude_reconstruction.run_mcmc(
                    prev,
                    **config.mcmc,
                )
        else:

            def p3_step(prev):
                return attitude_reconstruction.run_pnp(
                    prev,
                    **config.pnp,
                )

        steps = {
            "dictionary_p2.ecsv": _step_p2,
            "dictionary_p3.ecsv": p3_step,
            "dictionary_p4.ecsv": lambda prev: drone_data.correlate_drone_photo(
                prev,
                gps_offset=gps_offset,
                lever_arm_enu=getattr(config, "lever_arm_enu", None),
                **config.drone_correlation,
            ),
            "dictionary_p5.ecsv": lambda prev: (
                attitude_reconstruction._correct_tvec_with_gps(
                    dataDict=prev,
                    targetDict=load_dictionary(output_dir / "dictionary_p2.ecsv"),
                )
            ),
            # p6: LOS projection -- p5 attitude relative to each telescope-drone line of sight
            # (positions picked by name: params has all six, Lat included, for the click finder)
            "dictionary_p6.ecsv": lambda prev: (
                polarization_angle.gen_yaw_pitch_roll_all_telescopes(
                    prev,
                    GenParamFile.tel_positions_by_name(params, tel_names),
                    tel_names,
                    **config.polarization,
                )
            ),
        }

        # ── Step p7: Gaussian horn beam projected with the p6 solution (config `beam`) ──
        beam = None
        Ec = float(config.polarization.get("Ec", 0.0))
        if config.beam:
            beam = GaussianBeam.from_config(config.beam)
            logger.info(f"Step p7 beam: {beam}")
            steps["dictionary_p7.ecsv"] = lambda prev: beam.project_p6(prev, Ec=Ec)
        else:
            logger.warning(
                f"No `pipeline.beam` block in {config.config_path}: step p7 (Gaussian beam) skipped"
            )

        step_order = list(steps.keys())

        # ── Determine start point ──────────────────────────────────────────
        if start_from_dict:
            # Resolve to per-flight output dir if only a filename was given
            sfd_path = Path(os.path.expanduser(str(start_from_dict)))

            if not sfd_path.exists():
                sfd_resolved = output_dir / sfd_path.name

                if not sfd_resolved.exists():
                    raise FileNotFoundError(
                        f"Dictionary file '{start_from_dict}' not found. "
                        f"Also tried: {sfd_resolved}"
                    )

                sfd_path = sfd_resolved

            start_file = sfd_path.name

            if start_file not in step_order:
                raise ValueError(f"Unknown starting dictionary: {start_file}")

            start_index = step_order.index(start_file) + 1
            current_dict = self._ensure_polars(load_dictionary(str(sfd_path)))

            if start_file == "dictionary_p2.ecsv":
                raw_path = output_dir / "dictionary_p2_raw.ecsv"
                if not raw_path.exists():
                    # First time we've seen this flight's raw detections --
                    # the loaded dictionary_p2.ecsv is our only copy, keep it.
                    save_intermediate_results(
                        current_dict,
                        str(raw_path),
                        params["video_code"],
                        params["date"],
                        params["video_name"],
                    )
                else:
                    # dictionary_p2.ecsv on disk is already the *filtered*
                    # output of a prior run (the pipeline always persists it
                    # post-filter) -- never overwrite the true raw file with it.
                    logger.info(
                        f"{raw_path.name} already exists — leaving it untouched "
                        "(loaded dictionary_p2.ecsv is presumed already-filtered)."
                    )
                current_dict = self._ensure_polars(
                    target_finder.filter_targets(
                        current_dict.to_pandas(), **config.target_filter
                    )
                )
                if remove_by_eye:
                    print(
                        "\n👁  Manual review — RIGHT-click any target still wrong "
                        "after automated filtering, ENTER to confirm, close the "
                        "window to skip …"
                    )
                    current_dict = self._ensure_polars(
                        target_finder.remove_targets_by_eye(current_dict.to_pandas())
                    )
                # dictionary_p5.ecsv re-reads dictionary_p2.ecsv straight from
                # disk (see the step lambda above) rather than using
                # current_dict, so the on-disk file must stay in sync here too.
                save_intermediate_results(
                    current_dict,
                    str(output_dir / "dictionary_p2.ecsv"),
                    params["video_code"],
                    params["date"],
                    params["video_name"],
                )

            logger.info(f"Resuming photogrammetry from: {sfd_path}")

        else:
            start_index = 0
            current_dict = None

        # ── Run pipeline ───────────────────────────────────────────────────
        for i in range(start_index, len(step_order)):
            step_name = step_order[i]
            logger.info(f"Photogrammetry step: {step_name}")

            current_dict = self._ensure_polars(steps[step_name](current_dict))

            if step_name == "dictionary_p2.ecsv":
                save_intermediate_results(
                    current_dict,
                    str(output_dir / "dictionary_p2_raw.ecsv"),
                    params["video_code"],
                    params["date"],
                    params["video_name"],
                )
                current_dict = self._ensure_polars(
                    target_finder.filter_targets(
                        current_dict.to_pandas(), **config.target_filter
                    )
                )

            save_intermediate_results(
                current_dict,
                str(output_dir / step_name),
                params["video_code"],
                params["date"],
                params["video_name"],
            )

            if check_results:
                try:
                    self._run_check_results(
                        camera,
                        current_dict,
                        step_name,
                        Path(check_results),
                        draw_results_on_last_frame,
                        plot_targets_coordinates,
                        plot_attitude,
                        plot_drone_gps_alignment,
                        plot_telescope_pointing,
                        plot_telescope_attitude,
                        plot_beam_projection,
                    )
                except Exception as e:  # a diagnostic plot must not kill the run
                    logger.warning(f"Diagnostic plots of {step_name} failed: {e}")

        # ── Merge final results ────────────────────────────────────────────
        # Several steps re-emit columns unchanged from the step before them
        # (e.g. p4 carries p3's rvec_* through untouched, p5 carries p4's
        # GPS fix through untouched). Joining on "frame" alone would otherwise
        # duplicate each of those as "<col>_right" (polars' default join
        # suffix) -- drop the redundant copy instead so each quantity appears
        # exactly once, under its one name. `coalesce=True` does the same for
        # the "frame" key itself.
        # p6 is now gen_yaw_pitch_roll_all_telescopes (one row per
        # frame x tel_name, replacing the old p6+p7 pair below) -- joining it
        # on "frame" alone broadcasts each frame's p2-p5 columns across all
        # of that frame's telescopes, same as the old p6 join did.
        # p7 (Gaussian beam) = the p6 rows + beam columns: merged in place of p6 when it ran.
        last = 7 if "dictionary_p7.ecsv" in steps else 6
        p2, p3, p4, p5, p6 = [
            self._ensure_polars(
                load_dictionary(str(output_dir / f"dictionary_p{i}.ecsv"))
            )
            for i in (2, 3, 4, 5, last)
        ]

        df_merged = (
            p2.join(p3, on="frame", how="full", coalesce=True)
            .join(
                p4.drop(["rvec_x", "rvec_y", "rvec_z"]),
                on="frame",
                how="full",
                coalesce=True,
            )
            .join(
                p5.drop(["time", "drone_E", "drone_N", "drone_U"]),
                on="frame",
                how="full",
                coalesce=True,
            )
            .join(p6.drop("time"), on="frame", how="full", coalesce=True)
        )

        out_parquet = output_dir / "attitude_reconstruction.parquet"
        df_merged.write_parquet(str(out_parquet))
        logger.info(f"Photogrammetry result saved: {out_parquet}")

        # ── BOCK EKF: plot, and (use_bock) p6 + p7 on the EKF attitude at the IMU rate ──
        if use_bock is None:
            use_bock = bool(config.beam.get("use_bock", False))
        bock_version = self._bock_version(config.beam.get("bock_version"))
        tel_enu = self._telescopes_enu(params, tel_names)
        if check_results:
            self._beam_plots(
                Path(check_results),
                config,
                beam,
                Ec,
                p5,
                bock_version,
                camera,
                tel_enu,
                tel_names,
            )
        beam_bock = None
        if use_bock:
            if beam is None:
                logger.warning(
                    "use_bock: no `pipeline.beam` block -- BOCK beam projection skipped"
                )
            elif bock_version is None:
                logger.warning(
                    f"use_bock: no BOCK version in {self.flight_path / 'proc' / 'bock'} "
                    "-- BOCK beam projection skipped"
                )
            else:
                beam_bock = self._bock_beam(
                    bock_version,
                    p5,
                    config,
                    beam,
                    Ec,
                    params,
                    tel_names,
                    polarization_angle,
                    output_dir,
                    save_intermediate_results,
                    check_results,
                    plot_beam_projection,
                )

        version = PhotogrammetryVersion(
            version_name=datetime.datetime.now().strftime("rev_%Y%m%d_%H%M%S"),
            photogrammetry_data=df_merged,
            metadata={
                "flight_name": flight_name,
                "config_file": str(
                    config.config_path.resolve()
                ),  # absolute: BOCK re-opens it from elsewhere
                "camera_model": camera.data[1] if camera.data else None,
                "mount_rotation_zyx_deg": getattr(
                    config, "mount_rotation_zyx_deg", np.zeros(3)
                ).tolist(),
                "csv_file": str(csv_file),
                "output_dir": str(output_dir),
                "sync_offsets_s": sync_offsets,
                "start_from_dict": str(start_from_dict) if start_from_dict else None,
                "target_indices": target_indices,
                "mcmc_solution": mcmc_solution,
                "num_rows": df_merged.height,
                "use_bock": bool(use_bock),
                "bock_version": bock_version.version_name
                if beam_bock is not None
                else None,
                "bock_photo_version": bock_version.metadata.get("photo_version")
                if beam_bock is not None
                else None,
                "rtk_base": config.rtk_base,  # base actually used ("auto" resolved)
                "rtk_base_detection": auto_report.get(
                    "rtk_base"
                ),  # None unless rtk_base: auto
                "lens": config.lens,  # lens actually used ("auto" resolved)
                "lens_detection": auto_report.get("lens"),  # None unless lens: auto
                "config": config.settings(),  # settings as used (incl. changes made after loading)
                "config_yaml": config.raw_text,  # the YAML file as it was at run time
            },
            beam_bock=beam_bock,
        )
        if save_data:
            self._save_version(version)
        return version

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def resolve_auto_settings(self, config, csv_file, use_sync=True):
        """(config, report): `rtk_base: auto` and `lens: auto` resolved for this flight.

        As run_analysis does -- the RTK base from the drone log files + launchpad offset, the lens from a constellation match on a
        few frames with each calibration block. The returned config is a copy (the given one is unchanged);
        report = {"rtk_base": ..., "lens": ...} (None for a setting that was not "auto").
        """
        flight, camera, sync_offsets = self._synced_inputs(use_sync)
        return self._resolve_auto(
            config, flight, camera, sync_offsets, csv_file, use_sync
        )

    def _resolve_auto(self, config, flight, camera, sync_offsets, csv_file, use_sync):
        import copy

        # a config already resolved by resolve_auto_settings carries its report
        report = dict(
            getattr(config, "auto_report", None) or {"rtk_base": None, "lens": None}
        )
        rtk_base, rep = self._resolve_rtk_base(config, flight, csv_file)
        if rep is not None:
            report["rtk_base"] = rep
        if rep is not None:
            config = copy.deepcopy(config)
            config.rtk_base = rtk_base
        if getattr(config, "lens_auto", False):
            finder = self._build_target_finder(
                config,
                flight,
                camera,
                sync_offsets,
                self._geo_params(config, flight, csv_file),
                use_sync,
            )
            lens, report["lens"] = finder.probe_lens(
                config.lens_candidates(),
                scan_distance_threshold=config.finder.get(
                    "scan_distance_threshold", 10
                ),
                scan_margin=config.finder.get("scan_margin", 10),
                **(config.finder.get("constellation") or {}),
            )
            config = config.with_lens(lens)
        if config is not None and any(report.values()):
            config.auto_report = report
        return config, report

    @staticmethod
    def _geo_params(config, flight, csv_file) -> dict:
        from IPA_flight.IPA_flight.genParamFile import GenParamFile

        return GenParamFile.GeoPlot(
            csv_file=str(csv_file),
            reference_point=config.reference_point,
            flight=flight,
            dji_base_logged=getattr(config, "dji_base_logged", None),
            rtk_base=config.rtk_base,
        )

    def _build_target_finder(
        self, config, flight, camera, sync_offsets, params, use_sync
    ):
        from IPA_flight.IPA_flight.finder import TargetFinder

        target_finder = TargetFinder(
            self._build_dh_wrapper(flight, camera),
            params["geodetic_targets"],
            params["geodetic_tel_positions"],
            params["image_tel_positions"],
            config.camera_matrix,
            config.distortion_coeffs,
            params["reference_point"],
            params["video_code"],
        )
        # GPS/INS pose prior of finder.method = "constellation": RTK base correction
        target_finder.gps_offset = params["gps_offset"]
        # per-target colour (CSV "Color" column; None = finder.constellation.target_color)
        target_finder.target_colors = params.get("target_colors")
        # With use_sync the INS table of the aligned flight is already on the payload
        # GPS clock (see _synced_inputs): no offset to add
        target_finder.inclinometer_time_offset = 0.0
        return target_finder

    @staticmethod
    def _resolve_rtk_base(config, flight, csv_file):
        """(rtk_base for GenParamFile, detection report | None).

        config rtk_base "auto" -> detected
        from the flight's drone log files + launchpad offset (IPA_flight.utils.detect_rtk_base).
        """
        rtk_base = getattr(config, "rtk_base", None)
        if not (isinstance(rtk_base, str) and rtk_base.strip().lower() == "auto"):
            return rtk_base, None
        from IPA_flight.IPA_flight.utils import detect_rtk_base

        return detect_rtk_base(flight, csv_file, config.reference_point)

    @staticmethod
    def _ensure_polars(d) -> pl.DataFrame:
        if isinstance(d, pd.DataFrame):
            return pl.from_pandas(d)
        return d

    def _bock_version(self, version_name: str | None = None):
        """BOCK version of this flight (name, None = latest), None if there is none."""
        from pils.analyze.bock import BOCKAnalysis

        bock = BOCKAnalysis(self.flight)
        try:
            return (
                bock.load_version(version_name)
                if version_name
                else bock.get_latest_version()
            )
        except KeyError as e:
            logger.warning(f"BOCK version: {e}")
            return None

    @staticmethod
    def _telescopes_enu(params: dict, tel_names) -> dict:
        """{name: ENU (3,)} about params['reference_point'] for tel_names (positions picked by name, as p6)."""
        import pymap3d as pm
        from IPA_flight.IPA_flight.genParamFile import GenParamFile

        ref = np.asarray(params["reference_point"], dtype=float)
        pos = GenParamFile.tel_positions_by_name(params, tel_names)
        return {
            n: np.array(pm.geodetic2enu(*p, *ref), dtype=float)
            for n, p in zip(tel_names, pos, strict=False)
        }

    def _beam_plots(
        self, plot_dir, config, beam, Ec, p5, bock_version, camera, tel_enu, tel_names
    ) -> None:
        """plots/bock_ekf_attitude.jpg (BOCK EKF vs p5) and plots/beam_image_<tel>_frame<f>.jpg.

        The beam in image space, p5 pose of the frame. A failing plot is logged, never raised.
        """
        from pils.utils.bock_beam import (
            beam_image_map,
            plot_beam_image_map,
            plot_bock_ekf,
        )

        plot_dir.mkdir(parents=True, exist_ok=True)
        if bock_version is not None:
            try:
                path = plot_bock_ekf(
                    bock_version, p5, plot_dir / "bock_ekf_attitude.jpg"
                )
                logger.info(f"BOCK EKF plot ({bock_version.version_name}): {path}")
            except Exception as e:
                logger.warning(f"BOCK EKF plot failed: {type(e).__name__}: {e}")
        if beam is None:
            return

        from IPA_flight.IPA_flight.finder import _read_frame
        from scipy.spatial.transform import Rotation

        poses = p5.drop_nulls(["rvec_x_corr", "drone_E"]).sort("frame")
        frames = config.beam.get("plot_frames") or [
            int(poses["frame"][poses.height // 2])
        ]
        names = [
            n for n in (config.beam.get("plot_telescopes") or tel_names) if n in tel_enu
        ]
        for frame in frames:
            row = poses.filter(pl.col("frame") == int(frame))
            if row.height == 0:
                logger.warning(
                    f"Beam image map: frame {frame} has no p5 pose -- skipped"
                )
                continue
            R_CW = Rotation.from_rotvec(
                row.select(["rvec_x_corr", "rvec_y_corr", "rvec_z_corr"]).to_numpy()[0]
            ).as_matrix()
            C = row.select(["drone_E", "drone_N", "drone_U"]).to_numpy()[0]
            try:
                image = _read_frame(camera, int(frame))
                size = image.shape[1::-1]
            except Exception as e:
                logger.warning(
                    f"Beam image map: frame {frame} not readable ({e}) -- drawn without the image"
                )
                image, size = (
                    None,
                    (
                        int(round(2 * config.camera_matrix[0, 2])),
                        int(round(2 * config.camera_matrix[1, 2])),
                    ),
                )
            for name in names:
                try:
                    im = beam_image_map(
                        beam,
                        R_CW,
                        C,
                        tel_enu,
                        name,
                        config.camera_matrix,
                        config.distortion_coeffs,
                        size,
                        Ec=Ec,
                    )
                    path = plot_dir / f"beam_image_{name}_frame{int(frame)}.jpg"
                    plot_beam_image_map(
                        im,
                        image,
                        outpath=path,
                        title=f"Beam on the {name} detector plane in image space, frame {int(frame)} (p5 pose)",
                    )
                    logger.info(f"Beam image map: {path}")
                except Exception as e:
                    logger.warning(
                        f"Beam image map {name} frame {frame} failed: {type(e).__name__}: {e}"
                    )

    def _bock_beam(
        self,
        bock_version,
        p5,
        config,
        beam,
        Ec,
        params,
        tel_names,
        polarization_angle,
        output_dir,
        save_intermediate_results,
        check_results,
        plot_beam_projection,
    ) -> pl.DataFrame:
        """p6 + p7 on the BOCK EKF attitude.

        Writes dictionary_p5_bock (EKF in the p5 format), dictionary_p6_bock,
        dictionary_p7_bock.ecsv. Returns p7_bock.
        """
        from IPA_flight.IPA_flight.genParamFile import GenParamFile

        from pils.utils.bock_beam import bock_ekf_to_p5

        logger.info(
            f"use_bock: p6 + p7 on the BOCK EKF attitude {bock_version.version_name} "
            f"(BOCK ran on photogrammetry {bock_version.metadata.get('photo_version')})"
        )
        p5b = bock_ekf_to_p5(bock_version, p5, config.mount_rotation_zyx_deg)
        p6b = self._ensure_polars(
            polarization_angle.gen_yaw_pitch_roll_all_telescopes(
                p5b,
                GenParamFile.tel_positions_by_name(params, tel_names),
                tel_names,
                **config.polarization,
            )
        )
        # p6 rows = p5b rows per telescope, in order: carry the EKF frame and kind by position
        n_tel = len(tel_names)
        p6b = p6b.with_columns(
            pl.Series("frame", np.tile(p5b["frame"].to_numpy(), n_tel)),
            pl.Series("kind", np.tile(p5b["kind"].to_numpy(), n_tel)),
        )
        p7b = self._ensure_polars(beam.project_p6(p6b, Ec=Ec))
        for name, df in (("p5", p5b), ("p6", p6b), ("p7", p7b)):
            save_intermediate_results(
                df,
                str(output_dir / f"dictionary_{name}_bock.ecsv"),
                params["video_code"],
                params["date"],
                params["video_name"],
            )
        logger.info(
            f"use_bock: {p5b.height} EKF states x {n_tel} telescopes -> dictionary_p7_bock.ecsv"
        )
        if check_results:
            try:
                plot_beam_projection(
                    p7b, outpath=str(Path(check_results) / "beam_projection_bock.jpg")
                )
            except Exception as e:
                logger.warning(
                    f"BOCK beam projection plot failed: {type(e).__name__}: {e}"
                )
        return p7b

    @staticmethod
    def _run_check_results(
        camera,
        current_dict: pl.DataFrame,
        step_name: str,
        plot_dir: Path,
        draw_results_on_last_frame,
        plot_targets_coordinates,
        plot_attitude,
        plot_drone_gps_alignment,
        plot_telescope_pointing,
        plot_telescope_attitude,
        plot_beam_projection,
    ) -> None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        cols = current_dict.columns

        if "x" in cols and "y" in cols:
            plot_df = (
                current_dict.to_pandas()
                if hasattr(current_dict, "to_pandas")
                else current_dict
            )
            out = str(plot_dir / f"last_frame_{step_name}.jpg")
            if camera.is_image_sequence:
                draw_results_on_last_frame(
                    plot_df, image_sequence=camera.images, output_path=out
                )
            else:
                draw_results_on_last_frame(
                    plot_df, video_path=str(camera.path), output_path=out
                )
            plot_targets_coordinates(
                plot_df,
                output_path=str(plot_dir / f"targets_coords_{step_name}.jpg"),
            )

        if all(
            c in cols
            for c in ["rvec_x", "rvec_y", "rvec_z", "tvec_x", "tvec_y", "tvec_z"]
        ):
            plot_attitude(
                current_dict,
                rolling_window=4,
                output_path=str(plot_dir / f"attitude_{step_name}.jpg"),
            )

        if all(
            c in cols
            for c in [
                "drone_E",
                "drone_N",
                "drone_U",
                "tvec_E",
                "tvec_N",
                "tvec_U",
                "time",
            ]
        ):
            plot_drone_gps_alignment(
                current_dict,
                outpath=str(plot_dir / f"drone_gps_{step_name}.jpg"),
            )

        if all(c in cols for c in ["time", "yaw[deg]", "pitch[deg]", "roll[deg]"]):
            # p5: GPS-corrected PnP attitude of the drone, yaw/pitch/roll in NED vs time
            import matplotlib.pyplot as plt

            df = (
                current_dict.to_pandas()
                if hasattr(current_dict, "to_pandas")
                else current_dict
            ).sort_values("time")
            t0 = df["time"].iloc[0]
            t = df["time"] - t0
            fig, axes = plt.subplots(
                3, 1, figsize=(12, 8), sharex=True, constrained_layout=True
            )
            for ax, name in zip(axes, ["yaw", "pitch", "roll"], strict=False):
                ax.plot(t, df[f"{name}[deg]"], ".", ms=2, lw=0)
                ax.set_ylabel(f"{name} [deg]")
                ax.grid(alpha=0.3)
            axes[-1].set_xlabel(
                f"time - {datetime.datetime.fromtimestamp(t0, datetime.UTC):%Y-%m-%d %H:%M:%S} UTC [s]"
            )
            fig.suptitle(f"drone attitude (NED), {step_name}")
            fig.savefig(plot_dir / f"attitude_ned_{step_name}.jpg", dpi=120)
            plt.close(fig)

        if all(
            c in cols for c in ["tel_name", "time", "az", "el", "yaw", "pitch", "roll"]
        ):
            plot_telescope_pointing(
                current_dict,
                outpath=str(plot_dir / f"telescope_pointing_{step_name}.jpg"),
            )

        if all(c in cols for c in ["yaw_LOS", "pitch_LOS", "roll_LOS"]):
            plot_telescope_attitude(
                current_dict,
                outpath=str(plot_dir / f"telescope_attitude_{step_name}.jpg"),
            )

        if all(
            c in cols
            for c in [
                "tel_name",
                "time",
                "roll",
                "roll_beam",
                "theta_beam",
                "gain_beam_db",
            ]
        ):
            plot_beam_projection(
                current_dict,
                outpath=str(plot_dir / f"beam_projection_{step_name}.jpg"),
            )

    # ------------------------------------------------------------------
    # Versions (pils.store: proc/photogrammetry/rev_*/)
    # ------------------------------------------------------------------

    @property
    def _legacy_hdf5_path(self) -> Path:
        """Versions saved before the parquet store (one HDF5 group per version)."""
        return self.photogrammetry_dir / "photogrammetry_solution.h5"

    def _save_version(self, version: PhotogrammetryVersion) -> Path:
        """Save a version: ``photogrammetry/<version>/`` (see :mod:`pils.store`)."""
        tables = {"photogrammetry_data": version.photogrammetry_data}
        if version.beam_bock is not None:
            tables["beam_bock"] = version.beam_bock
        path = store.save_version(
            self.photogrammetry_dir,
            version.version_name,
            tables,
            version.metadata,
            kind="photogrammetry",
        )
        logger.info(f"Saved photogrammetry version '{version.version_name}' to {path}")
        return path

    def _legacy_versions(self) -> list[str]:
        if not self._legacy_hdf5_path.exists():
            return []
        import h5py  # only for the versions saved before the parquet store

        with h5py.File(self._legacy_hdf5_path, "r") as f:
            return sorted(f.keys())

    def _load_legacy_version(self, version_name: str) -> PhotogrammetryVersion:
        import h5py

        with h5py.File(self._legacy_hdf5_path, "r") as f:
            if version_name not in f:
                raise KeyError(
                    f"Version '{version_name}' not found in {self._legacy_hdf5_path}"
                )
            group = f[version_name]
            data = pl.read_parquet(
                io.BytesIO(group["photogrammetry_data"][()].tobytes())
            )
            beam_bock = (
                pl.read_parquet(io.BytesIO(group["beam_bock"][()].tobytes()))
                if "beam_bock" in group
                else None
            )
            metadata = json.loads(group.attrs["metadata"])
        return PhotogrammetryVersion(version_name, data, metadata, beam_bock)

    def load_version(self, version_name: str) -> PhotogrammetryVersion:
        """Load a saved version (also one saved in the HDF5 file by earlier versions).

        Raises
        ------
        KeyError
            If the version is not saved.
        """
        if version_name in store.list_versions(self.photogrammetry_dir):
            tables, metadata = store.load_version(self.photogrammetry_dir, version_name)
            return PhotogrammetryVersion(
                version_name,
                tables["photogrammetry_data"],  # type: ignore[arg-type]
                metadata,
                tables.get("beam_bock"),  # type: ignore[arg-type]
            )
        if version_name in self._legacy_versions():
            return self._load_legacy_version(version_name)
        raise KeyError(
            f"Version '{version_name}' not found in {self.photogrammetry_dir}"
        )

    def list_versions(self) -> list[str]:
        """Return the saved versions, oldest first (parquet revisions and earlier HDF5 ones)."""
        return sorted(
            set(store.list_versions(self.photogrammetry_dir))
            | set(self._legacy_versions())
        )

    def get_latest_version(self) -> PhotogrammetryVersion | None:
        """Return the latest version, or None if there is none."""
        versions = self.list_versions()
        return self.load_version(versions[-1]) if versions else None
