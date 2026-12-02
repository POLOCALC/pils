"""Steps of the payload computer's clock (pils.synchronizer.clock_steps)."""

import numpy as np
import polars as pl
import pytest

from pils.synchronizer.clock_steps import find_clock_steps, retime

# The clock after its last step (UNIX s at monotonic 0), and the clock as
# Flight_007 of 2026-11-28 had it: 16 days behind until 25.75 s after boot,
# then 1.3225 s ahead until 265.9 s
BOOT = 1_795_875_797.0
FORWARD, BACK = 1_402_674.312, -1.3225
STEP1, STEP2 = 25.75, 265.9


def system_time(monotonic):
    """The stepping system clock at monotonic times (s)."""
    before = BOOT - FORWARD - BACK
    return np.where(
        monotonic < STEP1,
        monotonic + before,
        np.where(monotonic < STEP2, monotonic + before + FORWARD, monotonic + BOOT),
    )


def imx5(rate=100.0, end=800.0):
    monotonic = np.arange(0.0, end, 1 / rate)
    return pl.DataFrame(
        {
            "monotonic_ns": (monotonic * 1e9).astype(np.int64),
            "timestamp_ns": (system_time(monotonic) * 1e9).astype(np.int64),
            "timestamp": system_time(monotonic),
        }
    )


def test_the_steps_are_found_from_the_monotonic_time():
    steps, final = find_clock_steps(imx5())
    assert [s.size_s for s in steps] == pytest.approx([FORWARD, BACK], abs=1e-3)
    assert [s.monotonic_s for s in steps] == pytest.approx([STEP1, STEP2], abs=0.011)
    assert final == pytest.approx(BOOT, abs=1e-3)


def test_a_clock_without_steps_has_none():
    table = pl.DataFrame(
        {"monotonic_ns": [0, 10**9, 2 * 10**9], "timestamp": [5.0, 6.0, 7.0]}
    )
    assert find_clock_steps(table) == ([], 5.0)
    assert find_clock_steps(pl.DataFrame({"timestamp": [1.0]})) is None


def test_a_table_with_the_monotonic_time_is_put_on_the_final_clock():
    table = imx5()
    steps, final = find_clock_steps(table)
    fixed = retime(table, steps, final)
    monotonic = table["monotonic_ns"].to_numpy() / 1e9
    np.testing.assert_allclose(fixed["timestamp"].to_numpy(), monotonic + BOOT)


def test_a_table_without_it_is_put_right_by_its_stretch():
    steps, final = find_clock_steps(imx5())
    # The ADC: 1161 Hz from boot until the first step, when it stopped
    monotonic = np.arange(0.5, STEP1 - 0.001, 1 / 1161)
    adc = pl.DataFrame({"timestamp": system_time(monotonic), "v": monotonic})
    fixed = retime(adc, steps, final)
    np.testing.assert_allclose(fixed["timestamp"].to_numpy(), monotonic + BOOT)


def test_rows_in_the_overlap_of_a_step_back_go_by_their_order():
    steps, final = find_clock_steps(imx5())
    # A camera at 5 Hz across the step back: 1.32 s of system times are
    # there twice; the frames' order tells which stretch they are in
    monotonic = np.arange(STEP1 + 0.1, 400.0, 0.2)
    camera = pl.DataFrame(
        {"timestamp": system_time(monotonic), "frame_num": np.arange(len(monotonic))}
    ).sample(fraction=1.0, shuffle=True, seed=1)  # rows in any order
    fixed = retime(camera, steps, final, order_col="frame_num").sort("frame_num")
    np.testing.assert_allclose(fixed["timestamp"].to_numpy(), monotonic + BOOT)


def test_without_steps_the_table_is_unchanged():
    table = pl.DataFrame({"timestamp": [1.0, 2.0]})
    assert retime(table, [], 0.0).equals(table)


def test_a_flight_synchronizes_its_payload_on_the_clock_after_the_steps(tmp_path):
    from pils.flight import Flight, PayloadData

    ins = imx5(rate=50.0, end=600.0).with_columns(
        pitch_deg=pl.Series(np.sin(np.arange(0.0, 600.0, 1 / 50)))
    )
    monotonic = np.arange(0.5, STEP1 - 0.001, 0.01)
    gps_t = np.arange(BOOT, BOOT + 600.0, 0.2)
    flight = Flight(
        {"drone_data_folder_path": "/x/drone", "aux_data_folder_path": "/x/aux"}
    )
    flight.raw_data.payload_data = PayloadData()
    flight.raw_data.payload_data.gps = pl.DataFrame(
        {
            "timestamp": gps_t,
            "lat_deg": 45 + 1e-4 * np.sin(gps_t / 50),
            "lon_deg": 9 + 1e-4 * np.cos(gps_t / 70),
            "h_ell_m": 100.0 + 0 * gps_t,
        }
    )
    flight.raw_data.payload_data.inclinometer = {"ins": ins}
    flight.raw_data.payload_data.adc = pl.DataFrame(
        {"timestamp": system_time(monotonic), "adc_v": monotonic + BOOT}
    )
    synced = flight.sync(target_rate={"payload": 10.0, "inclinometer": 10.0})
    assert [s["size_s"] for s in flight.sync_payload_clock_steps] == pytest.approx(
        [FORWARD, BACK], abs=1e-3
    )
    # the ADC's 25 s, on the right time: at the start of the GPS
    adc = synced["adc"].drop_nulls("adc_v")
    assert adc.height > 200
    np.testing.assert_allclose(
        adc["adc_v"].to_numpy(), adc["timestamp"].to_numpy(), atol=0.02
    )
    flight.save(tmp_path)
    loaded = Flight.load(tmp_path)
    assert loaded.sync_payload_clock_steps == flight.sync_payload_clock_steps
