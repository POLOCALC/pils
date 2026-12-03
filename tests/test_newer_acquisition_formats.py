"""File layouts of the newer acquisitions (2026): names, folders and log formats."""

import datetime
import os
import time

import numpy as np
import pytest

from pils.sensors.gps import GPS
from pils.sensors.IMU import IMU, STANDARD_GRAVITY
from pils.utils.tools import parse_log_datetime, read_alvium_log_time, read_log_time


@pytest.fixture
def rome_timezone():
    """Run with a local time zone that is not UTC (the Alvium logs are UTC)."""
    old = os.environ.get("TZ")
    os.environ["TZ"] = "Europe/Rome"
    time.tzset()
    yield
    if old is None:
        del os.environ["TZ"]
    else:
        os.environ["TZ"] = old
    time.tzset()


# -- logs -------------------------------------------------------------------


def test_parse_log_datetime_with_dashes():
    line = "2026-11-28 18:06:34.394 [INFO] Sensor ZED-F9P started"
    assert parse_log_datetime(line) == datetime.datetime(
        2026, 11, 28, 18, 6, 34, 394000
    )


def test_read_log_time_with_dashes(tmp_path):
    log = tmp_path / "flight.log"
    log.write_text("2026-11-28 18:06:34.394 [INFO] Sensor ZED-F9P started\n")
    start, date = read_log_time("Sensor ZED-F9", log)
    assert start == datetime.datetime(2026, 11, 28, 18, 6, 34, 394000)
    assert date == datetime.date(2026, 11, 28)


def test_alvium_earlier_log_is_utc_whatever_the_local_time_zone(
    tmp_path, rome_timezone
):
    log = tmp_path / "alvium.log"
    log.write_text(
        "[2025-06-12 10:00:00.123 - INFO] /data/frame_7.raw captured.\n"
        "[2025-06-12 10:00:00.623 - INFO] /data/frame_8.raw captured.\n"
    )
    table = read_alvium_log_time(None, log)
    expected = datetime.datetime(
        2025, 6, 12, 10, 0, 0, 123000, tzinfo=datetime.UTC
    ).timestamp()
    assert table["frame_num"].to_list() == [7, 8]
    assert table["timestamp"][0] == pytest.approx(expected)
    assert table["timestamp"][1] - table["timestamp"][0] == pytest.approx(0.5)


def test_alvium_keyphrase_selects_earlier_lines(tmp_path):
    log = tmp_path / "alvium.log"
    log.write_text(
        "[2025-06-12 10:00:00.123] Saving frame frame_1.raw\n"
        "[2025-06-12 10:00:00.200] Something about frame_2.raw\n"
    )
    assert read_alvium_log_time("Saving frame", log)["frame_num"].to_list() == [1]
    assert read_alvium_log_time(None, log)["frame_num"].to_list() == [1, 2]


def test_alvium_november_2026_lines_win_over_earlier_ones(tmp_path):
    log = tmp_path / "frame_timestamps.log"
    log.write_text(
        "[2026-11-28 18:00:00.000 - INFO] /data/frame_1.raw captured.\n"
        "host_time_ns=1764352800500000000 camera_time=1000 frame=1\n"
        "host_time_ns=1764352801000000000 camera_time=2000 frame=2\n"
    )
    table = read_alvium_log_time(None, log)
    assert table["frame_num"].to_list() == [1, 2]
    assert table["timestamp"].to_list() == pytest.approx([1764352800.5, 1764352801.0])
    assert "camera_time_s" in table.columns


# -- payload IMU ------------------------------------------------------------


def _write_bin(path, rows):
    path.write_text("".join(" ".join(str(v) for v in row) + "\n" for row in rows))


def test_imu_files_in_an_inertial_subfolder(tmp_path):
    sub = tmp_path / "Inertial_20261128_180634.bin"
    sub.mkdir()
    t0 = 1_764_352_800_000_000
    _write_bin(
        sub / "barometer.bin", [(t0 + i * 10_000, 1000.0 + i, 20.0) for i in range(5)]
    )
    _write_bin(
        sub / "accelerometer.bin", [(t0 + i * 10_000, 0.0, 0.0, 1.0) for i in range(5)]
    )
    (tmp_path / "._barometer.bin").write_bytes(b"\x00\x05")  # macOS resource fork

    imu = IMU(tmp_path)
    imu.load_all()

    assert imu.dirpath == sub
    assert imu.barometer.data is not None and imu.barometer.data.height == 5
    assert imu.accelerometer.data["acc_z"].to_list() == [1.0] * 5


def test_imu_accelerometer_and_gyroscope_from_the_imx5_csv(tmp_path):
    t0 = 1_764_352_800_000_000_000
    lines = [
        "timestamp_ns,acc_X_m_s2,acc_Y_m_s2,acc_Z_m_s2,pqr_P_rad_s,pqr_Q_rad_s,pqr_R_rad_s"
    ]
    lines += [
        f"{t0 + i * 2_000_000},0.0,0.0,{-STANDARD_GRAVITY},0.1,0.2,0.3"
        for i in range(4)
    ]
    (tmp_path / "IMX5-Sensors_20261128_180634_imu.csv").write_text(
        "\n".join(lines) + "\n"
    )
    (tmp_path / "accelerometer.bin").write_text("")  # empty in those acquisitions
    (tmp_path / "gyroscope.bin").write_text("")

    imu = IMU(tmp_path)
    imu.load_all()

    acc, gyro = imu.accelerometer.data, imu.gyroscope.data
    assert acc["acc_z"].to_list() == pytest.approx([-1.0] * 4)  # g
    assert gyro["gyro_y"].to_list() == pytest.approx([0.2] * 4)  # rad/s
    assert acc["timestamp"][0] == pytest.approx(t0 / 1e9)
    assert acc["timestamp_us"][0] == t0 // 1000
    assert np.all(np.diff(acc["timestamp"].to_numpy()) > 0)


# -- payload GPS ------------------------------------------------------------


def test_gps_file_named_by_the_receiver(tmp_path):
    (tmp_path / "._ZED-F9P_20261128_180634.bin").write_bytes(b"\x00")
    (tmp_path / "ZED-F9P_20261128_180634.bin").write_bytes(b"")
    gps = GPS(tmp_path)
    assert gps.data_path.name == "ZED-F9P_20261128_180634.bin"
    assert gps.logpath is None  # no log: the date comes from the receiver or the name
