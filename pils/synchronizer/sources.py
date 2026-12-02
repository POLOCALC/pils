"""Adding the sources to synchronize (GPS, inclinometer, camera, ...)."""

from __future__ import annotations

import logging

import polars as pl

logger = logging.getLogger(__name__)


def _require(data: pl.DataFrame, columns: list[str], what: str) -> None:
    """Raise ValueError if ``data`` lacks one of ``columns`` or has no rows."""
    missing = [col for col in columns if col not in data.columns]
    if missing:
        raise ValueError(f"{what} missing columns: {missing}")
    if len(data) == 0:
        raise ValueError(f"{what} data is empty")


class SourcesMixin:
    """The ``add_*`` methods of :class:`~pils.synchronizer.Synchronizer`.

    Each stores a source and the names of its columns, which
    :meth:`~pils.synchronizer.Synchronizer.synchronize` reads.
    """

    def _standardize_coordinate_columns(
        self, df: pl.DataFrame, column_mapping: dict[str, str]
    ) -> pl.DataFrame:
        """
        Rename GPS coordinate columns to standard names.

        Parameters
        ----------
        df : pl.DataFrame
            DataFrame with GPS columns to standardize
        column_mapping : dict[str, str]
            Mapping from column type to actual column name in the DataFrame
            Expected keys: 'lat_col', 'lon_col', 'alt_col', 'timestamp'

        Returns
        -------
        pl.DataFrame
            DataFrame with standardized coordinate column names:
            - lat_deg, lon_deg (WGS84)
            - h_ell_m (height above the WGS84 ellipsoid)
            - timestamp

        Notes
        -----
        The other columns keep their names.
        """
        rename_map = {}
        for key, standard in (
            ("lat_col", "lat_deg"),
            ("lon_col", "lon_deg"),
            ("alt_col", "h_ell_m"),
            ("timestamp", "timestamp"),
        ):
            name = column_mapping.get(key)
            if (
                name is not None
                and name in df.columns
                and name != standard
                and standard not in df.columns
            ):
                rename_map[name] = standard

        if rename_map:
            return df.rename(rename_map)
        return df

    def add_gps_reference(
        self,
        gps_data: pl.DataFrame,
        timestamp_col: str = "timestamp",
        lat_col: str = "lat_deg",
        lon_col: str = "lon_deg",
        alt_col: str = "h_ell_m",
    ) -> None:
        """
        Set GPS payload as reference timebase (mandatory).

        Parameters
        ----------
        gps_data : pl.DataFrame
            Polars DataFrame with GPS data
        timestamp_col : str, default='timestamp'
            Name of timestamp column
        lat_col : str, default='lat_deg'
            Name of latitude column
        lon_col : str, default='lon_deg'
            Name of longitude column
        alt_col : str, default='h_ell_m'
            Name of the ellipsoidal height column

        Raises
        ------
        ValueError
            If required columns are missing or data is empty
        """
        _require(gps_data, [timestamp_col, lat_col, lon_col, alt_col], "GPS payload")

        self._ref_height = gps_data[alt_col][0]
        self._ref_names = {
            "timestamp": timestamp_col,
            "lat_col": lat_col,
            "lon_col": lon_col,
            "alt_col": alt_col,
        }

        self.gps_payload = gps_data
        logger.info(f"Set GPS payload reference with {len(gps_data)} samples")

    def add_drone_gps(
        self,
        gps_data: pl.DataFrame | dict[str, pl.DataFrame],
        timestamp_col: str = "timestamp",
        lat_col: str = "lat_deg",
        lon_col: str = "lon_deg",
        alt_col: str = "h_ell_m",
    ) -> None:
        """
        Add drone GPS data for correlation.

        Parameters
        ----------
        gps_data : pl.DataFrame | Dict[str, pl.DataFrame]
            Polars DataFrame with GPS data, or dict containing GPS data
                timestamp_col : str, default='timestamp'
            Name of timestamp column
        lat_col : str, default='lat_deg'
            Name of latitude column
        lon_col : str, default='lon_deg'
            Name of longitude column
        alt_col : str, default='h_ell_m'
            Name of the ellipsoidal height column

        Raises
        ------
        ValueError
            If required columns are missing or data is empty
        """
        # Extract DataFrame from dict if needed
        if isinstance(gps_data, dict):
            if "gps" in gps_data:
                df = gps_data["gps"]
            elif "GPS" in gps_data:
                df = gps_data["GPS"]
            else:
                df = next(iter(gps_data.values()))
        else:
            df = gps_data

        _require(df, [timestamp_col, lat_col, lon_col, alt_col], "Drone GPS")

        self.drone_gps = df

        self._drone_names = {
            "timestamp": timestamp_col,
            "lat_col": lat_col,
            "lon_col": lon_col,
            "alt_col": alt_col,
        }

        logger.info(f"Added drone GPS with {len(gps_data)} samples")

    def add_litchi_gps(
        self,
        gps_data: pl.DataFrame,
        timestamp_col: str = "timestamp",
        lat_col: str = "lat_deg",
        lon_col: str = "lon_deg",
        alt_col: str = "h_rel_m",
        pitch_col: str = "gimbal_pitch_deg",
    ) -> None:
        """
        Add Litchi GPS data for correlation.

        Parameters
        ----------
        gps_data : pl.DataFrame
            Polars DataFrame with GPS data
        timestamp_col : str, default='timestamp'
            Name of timestamp column
        lat_col : str, default='lat_deg'
            Name of latitude column
        lon_col : str, default='lon_deg'
            Name of longitude column
        alt_col : str, default='h_rel_m'
            Name of the height above take-off. ``h_ell_m`` is added as this
            height plus the first ellipsoidal height of the reference GPS.
        pitch_col : str, default='gimbal_pitch_deg'
            Gimbal pitch, for the inclinometer and camera offsets

        Raises
        ------
        ValueError
            If required columns are missing or data is empty
        """
        _require(gps_data, [timestamp_col, lat_col, lon_col, alt_col], "Litchi GPS")

        # Take-off at the height of the reference GPS when it starts
        self.litchi_gps = gps_data.with_columns(
            (pl.col(alt_col) + self._ref_height).alias("h_ell_m")
        )

        self._litchi_names = {
            "timestamp": timestamp_col,
            "lat_col": lat_col,
            "lon_col": lon_col,
            "alt_col": "h_ell_m",
            "pitch": pitch_col,
        }

        logger.info(f"Added litchi GPS with {len(gps_data)} samples")

    def add_inclinometer(
        self,
        inclinometer_data: pl.DataFrame,
        timestamp_col: str = "timestamp",
        pitch_col: str = "pitch_deg",
        clock: str = "payload",
    ) -> None:
        """
        Add inclinometer data for pitch-based correlation.

        Parameters
        ----------
        inclinometer_data : pl.DataFrame
            Polars DataFrame with inclinometer data
        timestamp_col : str, default='timestamp'
            Name of timestamp column
        pitch_col : str, default='pitch_deg'
            Name of pitch column
        clock : {"payload", "own"}, default="payload"
            ``"payload"`` if its timestamps come from the payload computer's
            clock, as the other payload sensors (IMX-5), so that its offset
            applies to them too; ``"own"`` if it has its own clock (Kernel-100:
            log start time plus a sample counter). Then the payload clock is
            tied to it through the payload IMU gyroscope, if loaded.

        Raises
        ------
        ValueError
            If required columns are missing or data is empty
        """
        _require(inclinometer_data, [timestamp_col, pitch_col], "Inclinometer")

        self.inclinometer = inclinometer_data
        self._inclinometer_names = {"timestamp": timestamp_col, "pitch": pitch_col}
        self.inclinometer_clock = clock

        logger.info(f"Added inclinometer with {len(inclinometer_data)} samples")

    def add_camera(
        self,
        camera_data: pl.DataFrame,
        use_photogrammetry: bool = True,
        timestamp_col: str = "timestamp",
        pitch_col: str = "pitch_deg",
        camera_model: str | None = None,
    ):
        """Add camera data, aligned by its pitch (photogrammetry) or its clock."""
        if use_photogrammetry:
            _require(camera_data, [timestamp_col, pitch_col], "Photogrammetry")

            self._camera_model = "photogrammetry"

            self._camera_names = {"timestamp": timestamp_col, "pitch": pitch_col}
        else:
            self._camera_model = camera_model
            # The timestamp for every model (alvium: its clock), the pitch
            # for the sony
            self._camera_names = {"timestamp": timestamp_col, "pitch": pitch_col}

        self.camera = camera_data

    def add_drone_records(self, records: dict[str, pl.DataFrame]) -> None:
        """
        Add other drone records, aligned with the drone GPS offset.

        The records must have a ``timestamp`` column on the same clock as the
        drone GPS (for DJI .dat files, the GPS tick-time fit). Each record is
        synchronized as ``drone_<name>``. Records without timestamps are
        skipped.

        Parameters
        ----------
        records : dict[str, pl.DataFrame]
            Record tables by name, e.g. ``{"IMU_ATTI(0)": df}``.
        """
        for name, df in records.items():
            if "timestamp" not in df.columns or len(df) == 0:
                logger.info(f"Skipped drone record '{name}': no timestamps")
                continue
            self.drone_records[name] = df.filter(
                pl.col("timestamp").is_not_null()
            ).sort("timestamp")
            logger.info(f"Added drone record '{name}' with {len(df)} samples")

    def add_position_source(
        self,
        name: str,
        data: pl.DataFrame,
        lat_col: str,
        lon_col: str,
        alt_col: str,
        timestamp_col: str = "timestamp",
    ) -> None:
        """
        Add another source of the drone's position, with its own time offset.

        The offset is found by correlating its track with the reference GPS, as
        for the drone GPS and Litchi, and recorded as ``offsets["<name>_gps"]``.
        The synchronized table is ``<name>``, with its own column names (the
        heights are not converted: they may not be ellipsoidal).

        Parameters
        ----------
        name : str
            Name of the source, e.g. ``"telemetry"`` or ``"flight_record"``.
        data : pl.DataFrame
            The source's table, with positions only where it has a fix.
        lat_col, lon_col, alt_col : str
            Latitude, longitude and height columns.
        timestamp_col : str, default='timestamp'
            Name of the timestamp column.

        Raises
        ------
        ValueError
            If required columns are missing or data is empty
        """
        _require(data, [timestamp_col, lat_col, lon_col, alt_col], f"{name} position")
        self.position_sources[name] = data.sort(timestamp_col)
        self._position_names[name] = {
            "timestamp": timestamp_col,
            "lat_col": lat_col,
            "lon_col": lon_col,
            "alt_col": alt_col,
        }
        logger.info(f"Added position source {name} with {data.height} samples")

    def add_attached_table(
        self, name: str, data: pl.DataFrame, to: str | tuple[str, ...]
    ) -> None:
        """
        Add a table on the clock of a source that has a time offset.

        Each table is synchronized as ``name`` with the offset of ``to``
        (``"drone_gps"``, ``"<source>_gps"`` of :meth:`add_position_source`,
        ``"payload_clock"`` when :meth:`add_payload_clock_tie` found it); of
        several, the first one found: for example the gimbal log, which LAGER
        stamps with the payload computer's clock, as the drone telemetry.
        Without a timestamp, or with no offset for ``to``, it is left out.

        Parameters
        ----------
        name : str
            Name of the table in the synchronized data.
        data : pl.DataFrame
            Table with a ``timestamp`` column.
        to : str or tuple of str
            Key of the offset in :attr:`offsets` that applies to it, or keys
            in order of preference.
        """
        if "timestamp" not in data.columns or data.height == 0:
            logger.info(f"Skipped table '{name}': no timestamps")
            return
        self.attached_tables[name] = (
            data.filter(pl.col("timestamp").is_not_null()).sort("timestamp"),
            to,
        )
        logger.info(f"Added table '{name}' with {data.height} samples, offset of {to}")

    def add_payload_clock_tie(
        self, payload_attitude: pl.DataFrame, drone_attitude: pl.DataFrame, to: str
    ) -> None:
        """
        Tie the payload computer's clock to a drone clock through the drone's attitude.

        Two records of the same attitude (``timestamp``, ``roll_deg``,
        ``pitch_deg``, ``yaw_deg``): one stamped with the payload computer's
        clock (LAGER's telemetry of the drone), one on a drone clock whose
        offset is ``offsets[to]`` (the Matrice 400's flight record, on the
        aircraft's time). Without a Litchi pitch for the inclinometer, their
        offset is the payload clock's (``offsets["payload_clock"]``, method
        ``"drone_attitude"``): the inclinometer (on the payload clock), the
        other payload sensors and the gimbal log take it.

        Parameters
        ----------
        payload_attitude : pl.DataFrame
            The attitude stamped with the payload computer's clock.
        drone_attitude : pl.DataFrame
            The same attitude on the clock of ``to``.
        to : str
            Key of the drone clock's offset in :attr:`offsets`
            (``"drone_gps"`` or ``"<source>_gps"``).
        """
        columns = ["timestamp", "roll_deg", "pitch_deg", "yaw_deg"]
        _require(payload_attitude, columns, "payload attitude")
        _require(drone_attitude, columns, "drone attitude")
        self.clock_tie = (
            payload_attitude.sort("timestamp"),
            drone_attitude.sort("timestamp"),
            to,
        )
        logger.info(
            f"Payload clock tie: {payload_attitude.height} attitudes on the payload "
            f"clock, {drone_attitude.height} on the clock of {to}"
        )

    def add_payload_sensor(
        self,
        sensor_name: str,
        sensor_data: pl.DataFrame,
    ) -> None:
        """
        Add other payload sensor data (no correlation, simple alignment).

        Parameters
        ----------
        sensor_name : str
            Name of sensor (e.g., 'adc', 'imu')
        sensor_data : pl.DataFrame
            Polars DataFrame with sensor data

        Raises
        ------
        ValueError
            If sensor data is empty
        """
        if len(sensor_data) == 0:
            raise ValueError(f"Sensor {sensor_name} data is empty")

        self.other_payload[sensor_name] = sensor_data
        logger.info(
            f"Added payload sensor '{sensor_name}' with {len(sensor_data)} samples"
        )
