"""Tests for angle interpolation and drone records in the synchronizer."""

import numpy as np
import polars as pl
import pytest

from pils.synchronizer import Synchronizer, angle_period, interp_angle


class TestAnglePeriod:
    @pytest.mark.parametrize(
        "column",
        [
            "yaw",
            "roll",
            "pitch",
            "yaw(deg)",
            "RTK:yaw",
            "IMU_ATTI(0):yaw",
            "gimbalYaw",
            "gimbalYawAbs",
            "heading",
        ],
    )
    def test_degrees(self, column):
        assert angle_period(column) == 360.0

    def test_radians_and_raw(self):
        assert angle_period("yaw_rad") == pytest.approx(2 * np.pi)
        assert angle_period("gimbalYawRaw") == 3600.0
        assert angle_period("yawRaw") == 3600.0

    @pytest.mark.parametrize(
        "column",
        ["Controller:ctrl_yaw", "pqr_P_deg_s", "IMU_ATTI(0):gyroZ", "latitude"],
    )
    def test_not_angles(self, column):
        assert angle_period(column) is None


class TestInterpAngle:
    def test_crossing_180(self):
        out = interp_angle(np.array([0.5]), np.array([0.0, 1.0]), [179.0, -179.0])
        assert out[0] == pytest.approx(-180.0)

    def test_crossing_360(self):
        out = interp_angle(np.array([0.25]), np.array([0.0, 1.0]), [358.0, 2.0])
        assert out[0] == pytest.approx(359.0)

    def test_radians(self):
        xp = np.array([0.0, 1.0])
        out = interp_angle(np.array([0.5]), xp, [3.1, -3.1], period=2 * np.pi)
        assert abs(out[0]) == pytest.approx(np.pi)

    def test_nan_samples_and_outside(self):
        xp = np.arange(4.0)
        fp = np.array([170.0, np.nan, -170.0, -160.0])
        out = interp_angle(np.array([2.5, 5.0]), xp, fp)
        assert out[0] == pytest.approx(-165.0)
        assert np.isnan(out[1])


@pytest.fixture
def sync_with_drone():
    t = np.linspace(0, 100, 1000)
    position = {
        "latitude": 45.0 + 0.001 * np.sin(0.1 * t),
        "longitude": 10.0 + 0.001 * np.cos(0.1 * t),
        "altitude": 100.0 + 10.0 * np.sin(0.05 * t),
    }
    sync = Synchronizer()
    sync.add_gps_reference(
        pl.DataFrame({"timestamp": t, **position}),
        lat_col="latitude",
        lon_col="longitude",
        alt_col="altitude",
    )
    # The drone clock is 0.5 s ahead; the yaw turns through +-180
    sync.add_drone_gps(
        pl.DataFrame(
            {
                "timestamp": t + 0.5,
                **position,
                "yaw": (t * 10.0 + 180.0) % 360.0 - 180.0,
            }
        ),
        lat_col="latitude",
        lon_col="longitude",
        alt_col="altitude",
    )
    return sync


class TestSynchronize:
    def test_drone_yaw_across_the_wrap(self, sync_with_drone):
        result = sync_with_drone.synchronize(target_rate={"drone": 50.0})
        yaw = result["drone"]["yaw"].to_numpy()
        step = np.diff(yaw[np.isfinite(yaw)])
        step = (step + 180.0) % 360.0 - 180.0
        # 10 deg/s at 50 Hz: every step is 0.2 deg, also at the wrap
        np.testing.assert_allclose(step, 0.2, atol=1e-6)
        assert np.nanmin(yaw) >= -180.0 and np.nanmax(yaw) < 180.0

    def test_drone_records_take_drone_offset(self, sync_with_drone):
        t = np.arange(0, 101, 0.005)  # 200 Hz, drone clock
        sync_with_drone.add_drone_records(
            {
                "IMU_ATTI(0)": pl.DataFrame(
                    {
                        "tick": np.arange(t.size, dtype=np.int64),
                        "IMU_ATTI(0):pressure": t,
                        "IMU_ATTI(0):numSats": (t // 10).astype(np.int64),
                        "timestamp": t + 0.5,
                    }
                ),
                "no_time": pl.DataFrame({"tick": [1, 2]}),
            }
        )
        result = sync_with_drone.synchronize(
            target_rate={"drone": 10.0, "drone_records": 20.0}
        )
        assert "drone_no_time" not in result
        imu = result["drone_IMU_ATTI(0)"]
        offset = sync_with_drone.offsets["drone_gps"]["time_offset"]
        target = imu["timestamp"].to_numpy()
        assert target.size == 2001  # 100 s at 20 Hz
        # Back on the payload clock: drone time = target - offset
        drone_time = target - offset
        ok = np.isfinite(imu["IMU_ATTI(0):pressure"].to_numpy())
        np.testing.assert_allclose(
            imu["IMU_ATTI(0):pressure"].to_numpy()[ok],
            drone_time[ok] - 0.5,
            atol=1e-6,
        )
        # Integers hold the last value instead of being interpolated
        sats = imu["IMU_ATTI(0):numSats"].to_numpy()
        assert np.all(sats[np.isfinite(sats)] == np.floor(sats[np.isfinite(sats)]))

    def test_no_drone_offset_no_records(self):
        t = np.linspace(0, 10, 100)
        sync = Synchronizer()
        sync.add_gps_reference(
            pl.DataFrame({"timestamp": t, "lat": t, "lon": t, "alt": t}),
            lat_col="lat",
            lon_col="lon",
            alt_col="alt",
        )
        sync.add_drone_records({"IMU": pl.DataFrame({"timestamp": t, "yaw": t})})
        result = sync.synchronize(target_rate={"drone": 10.0})
        assert "drone_IMU" not in result


def reference_only(t_end):
    t = np.linspace(0, t_end, 1000)
    sync = Synchronizer()
    sync.add_gps_reference(
        pl.DataFrame({"timestamp": t, "lat": 45 + 0 * t, "lon": 10 + 0 * t, "alt": t}),
        lat_col="lat",
        lon_col="lon",
        alt_col="alt",
    )
    return sync


class TestGrids:
    def test_grid_spacing_is_one_over_rate(self):
        sync = reference_only(100.05)
        sync.add_payload_sensor(
            "adc", pl.DataFrame({"timestamp": np.arange(0, 100.05, 0.01), "v": 1.0})
        )
        result = sync.synchronize(target_rate={"payload": 7.0})
        t = result["adc"]["timestamp"].to_numpy()
        np.testing.assert_allclose(np.diff(t), 1 / 7.0, rtol=0, atol=1e-9)
        assert t[0] == 0.0 and t[-1] <= 100.05

    def test_camera_rate_with_repeated_timestamps(self):
        sync = reference_only(10.0)
        times = [0.0, 0.0, 0.5, 1.0, 1.0, 1.5, 2.0]
        sync.add_camera(
            pl.DataFrame({"timestamp": times, "exposure": np.arange(7.0)}),
            use_photogrammetry=False,
            camera_model="alvium",
        )
        result = sync.synchronize(target_rate={})
        assert sync.rates["camera"] == pytest.approx(2.0)
        assert result["camera"].height > 0

    def test_inclinometer_on_its_own_clock_without_litchi_warns(self, caplog):
        sync = reference_only(10.0)
        t = np.arange(0, 10, 0.01)
        sync.add_inclinometer(
            pl.DataFrame({"timestamp": t, "pitch_deg": np.sin(t)}),
            clock="own",
        )
        with caplog.at_level("WARNING"):
            result = sync.synchronize(target_rate={})
        assert "inclinometer" not in result
        assert "Inclinometer NOT synchronized" in caplog.text


class TestResampleTable:
    def test_rules(self):
        from datetime import datetime

        from pils.synchronizer import resample_table

        t = np.array([0.0, 1.0, 2.0, 3.0])
        df = pl.DataFrame(
            {
                "timestamp": t,
                "unix_time_ms": (t * 1000).astype(np.int64),
                "datetime": [datetime(2025, 1, 1)] * 4,
                "note": ["a", "b", "c", "d"],
                "insStatus": pl.Series([1, 1, 7, 7], dtype=pl.Int64),
                "posllh_hMSL": pl.Series([0, 10, 20, 30], dtype=pl.Int64),
                "flag": [True, False, True, True],
                "yaw": [170.0, -170.0, -160.0, None],
            }
        )
        target = np.array([-1.0, 0.5, 1.5, 2.5, 4.0])
        out = resample_table(df, t, target)
        assert out.columns == ["timestamp", "insStatus", "posllh_hMSL", "flag", "yaw"]
        assert out["insStatus"].dtype == pl.Int64
        assert out["insStatus"].to_list() == [None, 1, 1, 7, None]
        assert out["posllh_hMSL"].to_list() == [None, 5.0, 15.0, 25.0, None]
        assert out["flag"].to_list() == [None, True, False, True, None]
        assert out["yaw"][1] == pytest.approx(-180.0)
        assert out["yaw"][3] is None  # no value in the source
        assert out["yaw"][0] is None  # outside the source

    def test_drops_rows_without_time_and_sorts(self):
        from pils.synchronizer import resample_table

        df = pl.DataFrame({"timestamp": [2.0, None, 0.0], "v": [20.0, 99.0, 0.0]})
        out = resample_table(
            df, df["timestamp"].to_numpy().astype(float), np.array([1.0])
        )
        assert out["v"].to_list() == [10.0]

    def test_gap_of_dropped_rows_is_null(self):
        """RTK epochs without a solution are dropped: the gap is not bridged."""
        from pils.flight.sync import _valid_positions
        from pils.synchronizer import resample_table

        flags = [50, 50, 50, 0, 0, 0, 0, 0, 50, 50]
        t = np.arange(10.0)
        fixed = np.array(flags) == 50
        df = pl.DataFrame(
            {
                "timestamp": t,
                "rtk_lat_deg": np.where(fixed, 45.0 + 1e-5 * t, 0.0),
                "rtk_lon_deg": np.where(fixed, 10.0 + 1e-5 * t, 0.0),
                "rtk_pos_flag_1": pl.Series(flags, dtype=pl.Int64),
            }
        )
        df = _valid_positions(df, "rtk_lat_deg", "rtk_lon_deg")
        target = np.arange(0.0, 9.01, 0.5)
        out = resample_table(df, df["timestamp"].to_numpy(), target)
        gap = (target > 2.0) & (target < 8.0)
        assert out.filter(pl.Series(gap))["rtk_lat_deg"].null_count() == gap.sum()
        assert out.filter(pl.Series(gap))["rtk_pos_flag_1"].null_count() == gap.sum()
        kept = out.filter(pl.col("rtk_pos_flag_1") == 50)["timestamp"].to_list()
        assert kept == [0.0, 0.5, 1.0, 1.5, 2.0, 8.0, 8.5, 9.0]
        assert out["rtk_lat_deg"][1] == pytest.approx(45.0 + 0.5e-5)

    def test_gap_bridged_on_request(self):
        from pils.synchronizer import resample_table

        df = pl.DataFrame(
            {"timestamp": [0.0, 1.0, 2.0, 10.0], "v": [0.0, 1.0, 2.0, 10.0]}
        )
        target = np.array([6.0])
        assert resample_table(df, df["timestamp"].to_numpy(), target)["v"][0] is None
        out = resample_table(df, df["timestamp"].to_numpy(), target, max_gap=np.inf)
        assert out["v"][0] == pytest.approx(6.0)


def test_raw_and_sync_provenance(tmp_path):
    from pils import store
    from pils.flight import Flight, PayloadData

    flight = Flight({"drone_data_folder_path": "", "aux_data_folder_path": ""})
    flight.raw_data.payload_data = PayloadData()
    flight.raw_data.payload_data.gps = pl.DataFrame(
        {
            "timestamp": np.arange(0.0, 20.0),
            "lat_deg": np.full(20, 45.0),
            "lon_deg": np.full(20, 10.0),
            "h_ell_m": np.full(20, 100.0),
        }
    )
    synced = flight.sync()
    assert synced["reference_gps"].height == 20 * 100 - 99  # resampled at 100 Hz
    assert flight.sync_rates["reference_gps"] == 100.0
    revision = flight.save(tmp_path / "f")
    saved_at = store.read_manifest(tmp_path / "f" / "raw")["saved_at"]
    sync = store.read_manifest(tmp_path / "f" / "sync" / revision)
    assert sync["metadata"]["raw_saved_at"] == saved_at


class TestPayloadClock:
    """Payload sensors take the payload computer's clock offset."""

    @staticmethod
    def build(clock, with_imu=True):
        t = np.linspace(0, 200, 4001)
        pitch = 20 * np.sin(0.2 * t) + 8 * np.sin(0.53 * t)
        sync = Synchronizer()
        sync.add_gps_reference(
            pl.DataFrame(
                {
                    "timestamp": t,
                    "lat_deg": 45 + 1e-3 * np.sin(0.05 * t),
                    "lon_deg": 10 + 1e-3 * np.cos(0.07 * t),
                    "h_ell_m": 100 + 10 * np.sin(0.03 * t),
                }
            )
        )
        sync.add_litchi_gps(
            pl.DataFrame(
                {
                    "timestamp": t,
                    "lat_deg": 45 + 1e-3 * np.sin(0.05 * t),
                    "lon_deg": 10 + 1e-3 * np.cos(0.07 * t),
                    "h_rel_m": 10 * np.sin(0.03 * t),
                    "gimbal_pitch_deg": pitch,
                }
            )
        )
        rate = np.gradient(pitch, t)
        # Inclinometer clock 1.3 s ahead of the reference
        sync.add_inclinometer(
            pl.DataFrame(
                {"timestamp": t + 1.3, "pitch_deg": pitch, "gyro_y_deg_s": rate}
            ),
            clock=clock,
        )
        if with_imu:
            # Payload computer clock 0.2 s behind the reference
            sync.add_payload_sensor(
                "imu_gyroscope",
                pl.DataFrame({"timestamp": t - 0.2, "gyro_y_rad_s": np.radians(rate)}),
            )
        sync.add_payload_sensor("adc", pl.DataFrame({"timestamp": t - 0.2, "a": t}))
        return sync

    def test_own_clock_tied_through_imu_gyro(self):
        sync = self.build("own")
        sync.synchronize(target_rate={"drone": 10.0, "payload": 10.0})
        clock = sync.offsets["payload_clock"]
        assert clock["method"] == "imu_gyro"
        assert clock["time_offset"] == pytest.approx(0.2, abs=0.01)
        assert sync.offsets["inclinometer"]["time_offset"] == pytest.approx(
            -1.3, abs=0.01
        )

    def test_payload_clock_inclinometer(self):
        sync = self.build("payload")
        sync.synchronize(target_rate={"drone": 10.0, "payload": 10.0})
        clock = sync.offsets["payload_clock"]
        assert clock["method"] == "inclinometer"
        assert clock["time_offset"] == pytest.approx(-1.3, abs=0.01)

    def test_own_clock_without_imu(self):
        sync = self.build("own", with_imu=False)
        sync.synchronize(target_rate={"drone": 10.0, "payload": 10.0})
        assert sync.offsets["payload_clock"] == {"time_offset": 0.0, "method": "none"}


class TestPayloadClockFromDroneAttitude:
    """Without Litchi: the payload clock from the drone's attitude (Matrice 400)."""

    @staticmethod
    def build(match=True, litchi=False):
        t = np.linspace(0, 300, 6001)
        lat = 45 + 1e-3 * np.sin(0.05 * t)
        lon = 10 + 1e-3 * np.cos(0.07 * t)
        h = 100 + 10 * np.sin(0.03 * t)
        roll = 3 * np.sin(0.31 * t)
        pitch = 5 * np.sin(0.17 * t) + 2 * np.sin(0.61 * t)
        # yaw turning through +-180 (unwrapped for the match)
        yaw = (40 * t / 30 + 30 * np.sin(0.09 * t) + 180) % 360 - 180
        sync = Synchronizer()
        sync.add_gps_reference(
            pl.DataFrame({"timestamp": t, "lat_deg": lat, "lon_deg": lon, "h_ell_m": h})
        )
        # The flight record: its clock 0.3 s behind the reference
        record = pl.DataFrame(
            {
                "timestamp": t - 0.3,
                "abs_lat_deg": lat,
                "abs_lon_deg": lon,
                "abs_h_m": h,
                "roll_deg": roll,
                "pitch_deg": pitch,
                "yaw_deg": yaw,
            }
        )
        sync.add_position_source(
            "flight_record", record, "abs_lat_deg", "abs_lon_deg", "abs_h_m"
        )
        if litchi:
            sync.add_litchi_gps(
                pl.DataFrame(
                    {
                        "timestamp": t,
                        "lat_deg": lat,
                        "lon_deg": lon,
                        "h_rel_m": h - 100,
                        "gimbal_pitch_deg": pitch,
                    }
                )
            )
        # The payload computer's clock 0.7 s ahead of the reference
        payload_t = t + 0.7
        telemetry = pl.DataFrame(
            {
                "timestamp": payload_t,
                "roll_deg": roll if match else np.cos(0.4 * t),
                "pitch_deg": pitch if match else np.sin(1.3 * t),
                "yaw_deg": yaw if match else 10 * np.cos(0.8 * t),
            }
        )
        sync.add_payload_clock_tie(telemetry, record, to="flight_record_gps")
        sync.add_inclinometer(
            pl.DataFrame({"timestamp": payload_t, "pitch_deg": pitch}), clock="payload"
        )
        sync.add_payload_sensor("adc", pl.DataFrame({"timestamp": payload_t, "a": t}))
        sync.add_attached_table(
            "gimbal",
            pl.DataFrame({"timestamp": payload_t, "g": t}),
            to=("payload_clock", "flight_record_gps"),
        )
        return sync

    def test_the_payload_sensors_and_gimbal_take_the_tie(self):
        sync = self.build()
        result = sync.synchronize(
            target_rate={"drone": 10.0, "payload": 10.0, "gimbal": 10.0}
        )
        clock = sync.offsets["payload_clock"]
        assert clock["method"] == "drone_attitude"
        assert clock["via"] == "flight_record_gps"
        assert clock["time_offset"] == pytest.approx(-0.7, abs=0.01)
        assert clock["correlation"] > 0.99
        assert sync.offsets["inclinometer"]["time_offset"] == pytest.approx(
            -0.7, abs=0.01
        )
        # on the reference time, each table holds its own time t
        for name, column in (("adc", "a"), ("gimbal", "g")):
            table = result[name].drop_nulls(column)
            np.testing.assert_allclose(
                table[column].to_numpy(), table["timestamp"].to_numpy(), atol=0.02
            )

    def test_attitudes_that_do_not_match_leave_the_clock_untied(self):
        sync = self.build(match=False)
        result = sync.synchronize(
            target_rate={"drone": 10.0, "payload": 10.0, "gimbal": 10.0}
        )
        assert sync.offsets["payload_clock"]["method"] == "none"
        # the gimbal falls back to the next clock
        assert "gimbal" in result

    def test_a_litchi_pitch_comes_first(self):
        sync = self.build(litchi=True)
        sync.synchronize(target_rate={"drone": 10.0, "payload": 10.0})
        assert sync.offsets["payload_clock"]["method"] == "inclinometer"
        assert sync.offsets["payload_clock"]["time_offset"] == pytest.approx(
            -0.7, abs=0.01
        )
