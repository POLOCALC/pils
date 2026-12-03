"""Payload IMU: accelerometer, gyroscope, barometer and magnetometer files."""

import io
import logging
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)

# Columns after the timestamp (microseconds since the epoch) in each file
SENSOR_COLUMNS = {
    "baro": ["pressure", "temperature"],
    "magneto": ["mag_x", "mag_y", "mag_z"],
    "accelero": ["acc_x", "acc_y", "acc_z"],
    "gyro": ["gyro_x", "gyro_y", "gyro_z"],
}

# File name patterns in the sensors folder, newest first
SENSOR_FILES = {
    "baro": ("*_BAR.bin", "barometer.bin"),
    "magneto": ("*_MAG.bin", "magnetometer.bin"),
    "accelero": ("*_ACC.bin", "accelerometer.bin"),
    "gyro": ("*_GYR.bin", "gyroscope.bin"),
}

# Shorter than this, a sensor is reported as stopped early
SHORT_RECORDING_S = 60.0

# IMX5 raw IMU CSV (``*_INC_imu.csv`` / ``IMX5-Sensors_*_imu.csv``): in the
# acquisitions that have it the ``.bin`` accelerometer and gyroscope are
# empty, and these are read instead. Column -> (SENSOR_COLUMNS name, scale):
# accelerations m/s^2 -> g, angular rates stay rad/s. IMX5 body frame.
STANDARD_GRAVITY = 9.80665
IMX5_COLUMNS = {
    "accelero": {
        "acc_X_m_s2": ("acc_x", 1 / STANDARD_GRAVITY),
        "acc_Y_m_s2": ("acc_y", 1 / STANDARD_GRAVITY),
        "acc_Z_m_s2": ("acc_z", 1 / STANDARD_GRAVITY),
    },
    "gyro": {
        "pqr_P_rad_s": ("gyro_x", 1.0),
        "pqr_Q_rad_s": ("gyro_y", 1.0),
        "pqr_R_rad_s": ("gyro_z", 1.0),
    },
}
IMX5_IMU_PATTERNS = ("*_INC_imu.csv", "IMX5*_imu.csv")


def _visible(paths) -> list[Path]:
    """Sorted, without macOS ``._`` resource-fork files."""
    return sorted(p for p in paths if not p.name.startswith("."))


def _find_file(dirpath: Path, sensor_type: str) -> Path | None:
    for pattern in SENSOR_FILES[sensor_type]:
        matches = _visible(Path(dirpath).glob(pattern))
        if matches:
            return matches[0]
    return None


def _find_imx5(dirpath: Path) -> Path | None:
    """First non-empty IMX5 raw IMU CSV in ``dirpath``, or None."""
    for pattern in IMX5_IMU_PATTERNS:
        for path in _visible(Path(dirpath).glob(pattern)):
            if path.stat().st_size > 0:
                return path
    return None


class IMUSensor:
    """
    Individual IMU sensor (barometer, accelerometer, gyroscope, or magnetometer).

    Each file is text, one sample per line: the timestamp in microseconds
    since the epoch, then the values (see ``SENSOR_COLUMNS``). Accelerations
    are in g, pressure in hPa and temperature in deg C; gyroscope and
    magnetometer values are as logged.

    Attributes
    ----------
    path : Path or None
        Path to sensor data file (None if the payload has no such file).
    type : str
        Sensor type (baro, accelero, gyro, magneto).
    data : Optional[pl.DataFrame]
        Polars DataFrame with sensor data (None until load_data is called,
        or if the file is missing or empty).
    """

    def __init__(self, path: str | Path | None, sensor_type: str) -> None:
        """Initialize IMU sensor.

        Parameters
        ----------
        path : Union[str, Path] or None
            Path to sensor file.
        sensor_type : str
            Sensor type (baro, accelero, gyro, magneto).
        """
        self.path = Path(path) if path is not None else None
        self.type = sensor_type
        self.data: pl.DataFrame | None = None

    def load_data(self) -> None:
        """
        Load sensor data from the file.

        Sets the `data` attribute with a polars DataFrame containing:

        - ``timestamp``: seconds since the epoch
        - ``timestamp_us``: microseconds since the epoch, as logged
        - the sensor columns (defined in SENSOR_COLUMNS)
        - ``datetime``: UTC

        A recording that stopped uncleanly ends with zero bytes or a cut
        line; these, and any other malformed line, are dropped. Barometer
        samples with zero pressure (the first one) are dropped too.
        """
        self.data = None
        if self.path is None or not self.path.exists():
            return
        if self.path.suffix.lower() == ".csv":
            self._load_imx5()
            return
        raw = self.path.read_bytes()
        end = raw.find(b"\x00")
        if end >= 0:
            raw = raw[:end]
        # The last line is complete only if it ends with a newline
        raw = raw[: raw.rfind(b"\n") + 1]
        if not raw:
            return

        columns = ["timestamp_us", *SENSOR_COLUMNS[self.type]]
        data = pl.read_csv(
            io.BytesIO(raw),
            has_header=False,
            new_columns=columns,
            separator=" ",
            infer_schema_length=0,
            truncate_ragged_lines=True,
        )
        data = data.with_columns(
            pl.col("timestamp_us").cast(pl.Int64, strict=False),
            *(pl.col(c).cast(pl.Float64, strict=False) for c in columns[1:]),
        ).drop_nulls()
        if self.type == "baro":
            data = data.filter(pl.col("pressure") != 0)
        if self.type == "magneto":
            data = data.with_columns(pl.col(columns[1:]).cast(pl.Int64))
        dropped = raw.count(b"\n") - data.height
        if dropped:
            logger.info(f"{self.path.name}: dropped {dropped} malformed lines")

        data = data.with_columns(
            (pl.col("timestamp_us") / 1e6).alias("timestamp"),
            pl.from_epoch(pl.col("timestamp_us"), time_unit="us")
            .dt.replace_time_zone("UTC")
            .alias("datetime"),
        ).select(["timestamp", "timestamp_us", *columns[1:], "datetime"])
        if data.is_empty():
            return
        span = data["timestamp"][-1] - data["timestamp"][0]
        if span < SHORT_RECORDING_S:
            logger.warning(
                f"{self.path.name}: only {span:.1f} s of data, the recording "
                "stopped early"
            )
        self.data = data

    def _load_imx5(self) -> None:
        """Accelerometer or gyroscope from the IMX5 raw IMU CSV.

        Same columns as the ``.bin`` files (accelerations in g, angular rates
        in rad/s); ``timestamp_ns`` gives ``timestamp`` and ``timestamp_us``.
        """
        columns = IMX5_COLUMNS[self.type]
        assert self.path is not None
        data = (
            pl.read_csv(self.path)
            .select(
                (pl.col("timestamp_ns") / 1e9).alias("timestamp"),
                (pl.col("timestamp_ns") // 1000).alias("timestamp_us"),
                *(
                    (pl.col(src).cast(pl.Float64) * scale).alias(dst)
                    for src, (dst, scale) in columns.items()
                ),
                pl.from_epoch(pl.col("timestamp_ns"), time_unit="ns")
                .dt.cast_time_unit("us")
                .dt.replace_time_zone("UTC")
                .alias("datetime"),
            )
            .drop_nulls()
        )
        self.data = data if not data.is_empty() else None


class IMU:
    """
    IMU sensor container with barometer, accelerometer, gyroscope, and magnetometer.

    Attributes
    ----------
    dirpath : Path
        Directory containing IMU sensor files.
    barometer : IMUSensor
        Barometer sensor instance.
    accelerometer : IMUSensor
        Accelerometer sensor instance.
    gyroscope : IMUSensor
        Gyroscope sensor instance.
    magnetometer : IMUSensor
        Magnetometer sensor instance.
    """

    def __init__(self, dirpath: Path) -> None:
        """
        Initialize IMU with all four sensors.

        Parameters
        ----------
        dirpath : Path
            Directory containing sensor files: ``*_BAR.bin``, ``*_ACC.bin``,
            ``*_GYR.bin`` and ``*_MAG.bin``. Newer acquisitions write them
            into an ``Inertial_<timestamp>.bin/`` subfolder, used when the
            directory has none of them. When an IMX5 raw IMU file
            (``*_INC_imu.csv`` or ``IMX5-Sensors_*_imu.csv``) is in
            ``dirpath``, the accelerometer and gyroscope are read from it
            (in those acquisitions the ``.bin`` ones are empty).
        """
        dirpath = Path(dirpath)
        imx5_path = _find_imx5(dirpath)
        if all(_find_file(dirpath, kind) is None for kind in SENSOR_FILES):
            subdirs = [
                p for p in _visible(dirpath.glob("Inertial_*.bin")) if p.is_dir()
            ]
            if subdirs:
                dirpath = subdirs[0]
        self.dirpath = dirpath
        if imx5_path is not None:
            logger.info(f"IMU accelerometer/gyroscope from the IMX5: {imx5_path}")
        self.barometer = IMUSensor(_find_file(self.dirpath, "baro"), "baro")
        self.accelerometer = IMUSensor(
            imx5_path or _find_file(self.dirpath, "accelero"), "accelero"
        )
        self.gyroscope = IMUSensor(
            imx5_path or _find_file(self.dirpath, "gyro"), "gyro"
        )
        self.magnetometer = IMUSensor(_find_file(self.dirpath, "magneto"), "magneto")

    def load_all(self) -> None:
        """
        Load data for all IMU sensors.

        Calls load_data() on each sensor (barometer, accelerometer,
        gyroscope, magnetometer).

        Raises
        ------
        FileNotFoundError
            If the folder has none of the IMU files.
        """
        sensors = [s for s in vars(self).values() if isinstance(s, IMUSensor)]
        if all(sensor.path is None for sensor in sensors):
            raise FileNotFoundError(f"No IMU files in {self.dirpath}")
        for sensor in sensors:
            sensor.load_data()

    @property
    def data(self) -> dict[str, pl.DataFrame] | None:
        """The loaded sensors with data, by name, or None if there are none."""
        tables = {
            name: sensor.data
            for name, sensor in vars(self).items()
            if isinstance(sensor, IMUSensor) and sensor.data is not None
        }
        return tables or None
