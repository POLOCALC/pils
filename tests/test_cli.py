"""Tests for the pils command line."""

import numpy as np
import pytest

from pils.cli import build_parser, main


def test_parser():
    args = build_parser().parse_args(["power", "flight_x", "-t", "satp1", "-w", "ws0"])
    assert (args.telescope, args.wafer_slot, args.bandpass) == ("satp1", "ws0", "gab")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["lab", "unknown", "folder"])


def test_power_target_from_the_primary_pointing():
    from pils.cli import power_target

    def flight(*entries):
        return {"flight_name": "flight_x", "pointings": list(entries) or None}

    sat = {"telescope": "SATp3", "target": "wafer", "wafer": "ws2", "role": "primary"}
    joined = {
        "telescope": "SATp1",
        "target": "wafer",
        "wafer": "ws0",
        "role": "secondary",
    }
    assert power_target(flight(sat, joined), None, None) == ("satp3", "ws2")
    assert power_target(flight(sat), "SATP3", None) == ("SATP3", "ws2")
    assert power_target(flight(sat), None, "ws5") == ("satp3", "ws5")
    # Given in full, the pointing is not read (nothing recorded: as before)
    assert power_target(flight(), "satp1", "ws0") == ("satp1", "ws0")
    full = {"telescope": "SATp1", "target": "focal_plane", "role": "primary"}
    lat = {"telescope": "LAT", "target": "tube", "tube": "i1", "role": "primary"}
    for meta, given, said in [
        (flight(), (None, None), "no primary pointing recorded: give -t and -w"),
        (flight(joined), (None, None), "no primary pointing"),
        (flight(sat), ("satp1", None), "pointed SATp3 ws2, not satp1: give -w too"),
        (flight(full), (None, None), "pointed SATp1 full FP, not one wafer"),
        (flight(lat), (None, None), "pointed LAT i1, not one wafer"),
    ]:
        with pytest.raises(ValueError, match=said):
            power_target(meta, *given)


def test_lab_vna_dry_run_and_save(tmp_path, capsys):
    folder = tmp_path / "attenuation"
    folder.mkdir()
    lines = ["# GHz S dB R 50\n"]
    for f in np.arange(83.0, 103.0, 0.05):
        lines.append(f"{f} -20 0 -3 0 -3 0 -20 0\n")
    (folder / "20260617_140000_raw.s2p").write_text("".join(lines))

    assert main(["lab", "vna", str(folder), "--dry-run"]) == 0
    assert "not saved" in capsys.readouterr().out
    assert not (folder / "proc").exists()

    out = tmp_path / "out"
    assert main(["lab", "vna", str(folder), "--output-dir", str(out), "--no-plot"]) == 0
    assert list((out / "proc" / "vna").glob("*/rev_*/summary.parquet"))
