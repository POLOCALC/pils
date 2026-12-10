"""Command line for the lab and telescope analyses and flight packaging.

Examples
--------
::

    pils lab vna /mnt/data/POLOCALC/lab/WR10/attenuator/ATT_002/attenuation
    pils lab beam .../antenna/ANT_001/radiation_pattern --nominal-gain 15
    pils lab mult-diode .../detector/DET_001/responsivity
    pils power flight_20251201_1515 -t satp1 -w ws0
    pils package flight_20251208_1927 flight_20251208_2010
    pils package /mnt/data/POLOCALC/campaigns/202511/20251208/flight_20251208_1927
    pils quicklook flight_20251208_1927 --ppk optimized.conf
    pils timing /mnt/data/POLOCALC/campaigns/202511/20251208/flight_20251208_1927

Runs are saved (results file + plots) unless ``--dry-run``; ``--output-dir``
writes them somewhere else than the data folders.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

from pils.utils.logging_config import get_logger

logger = get_logger(__name__)


def _print_table(title: str, table: Any) -> None:
    print(f"\n{title}")
    print(table)


def _lab(args: argparse.Namespace) -> int:
    from pils.lab_analysis import (
        BeamAnalysis,
        LabStore,
        MultiplierDiodeAnalysis,
        VNAAnalysis,
    )

    save = not args.dry_run
    plot = save and not args.no_plot
    common = {"stem": args.stem, "output_dir": args.output_dir}
    if args.kind == "vna":
        vna = VNAAnalysis.from_folder(args.folder, **common)
        version = vna.run_analysis(corrected=args.corrected, save_data=save, plot=plot)
        _print_table("S parameters per frequency", version["summary"])
    elif args.kind == "beam":
        beam = BeamAnalysis.from_folder(args.folder, **common)
        version = beam.run_analysis(
            nominal_gain_dbi=args.nominal_gain,
            n_fwhm=args.n_fwhm,
            store=LabStore(args.lab_root),
            save_data=save,
            plot=plot,
        )
        _print_table("Gain", version["gain"])
    else:
        run = MultiplierDiodeAnalysis.from_folder(args.folder, **common)
        version = run.run_analysis(
            store=LabStore(args.lab_root), save_data=save, plot=plot
        )
        _print_table("Corrections", version["corrections"])
    state = "saved" if save else "not saved (dry run)"
    print(f"\n{version.version_name} {state}")
    return 0


def power_target(
    meta: dict[str, Any], telescope: str | None, wafer_slot: str | None
) -> tuple[str, str]:
    """Return the telescope and wafer slot of ``pils power``: those given, else the flight's.

    What is not given comes from the flight's primary pointing (STOUT), when it is one wafer
    of a SAT; given a telescope other than the primary's, the wafer must be given too.
    Raises ValueError, saying what to give, when the pointing does not answer.
    """
    if telescope and wafer_slot:
        return telescope, wafer_slot
    from pils.integrations.stout import pointings as stout_pointings

    name = meta.get("flight_name", "the flight")
    first = stout_pointings.primary(meta.get("pointings"))
    if first is None:
        raise ValueError(f"{name} has no primary pointing recorded: give -t and -w")
    label = stout_pointings.describe_entry(first)
    if telescope and telescope.lower() != first["telescope"].lower():
        raise ValueError(f"{name} pointed {label}, not {telescope}: give -w too")
    if first.get("target") != "wafer" or not first.get("wafer"):
        raise ValueError(f"{name} pointed {label}, not one wafer: give -t and -w")
    if not first["telescope"].lower().startswith("satp"):
        raise ValueError(
            f"{name} pointed {label}: the power is of a SAT's wafer, give -t and -w"
        )
    return telescope or first["telescope"].lower(), wafer_slot or first["wafer"]


def _power(args: argparse.Namespace) -> int:
    from pils.analyze.power import PowerAnalysis
    from pils.flight import Flight
    from pils.lab_analysis import LabStore
    from pils.loader.stout import StoutLoader

    meta = StoutLoader().load_single_flight(flight_name=args.flight)
    if meta is None:
        print(f"Flight {args.flight} not found", file=sys.stderr)
        return 1
    try:
        args.telescope, args.wafer_slot = power_target(
            meta, args.telescope, args.wafer_slot
        )
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print(f"{args.flight}: {args.telescope} {args.wafer_slot}")
    flight = Flight(meta)
    sensors_dir = Path(meta["aux_data_folder_path"]) / "sensors"
    sensors = ["adc", "inclinometer", "gps"]
    if any(sensors_dir.glob("*TMP*.csv")):  # LM76
        sensors.insert(0, "lm76")
    flight.add_sensor_data(sensors)
    flight.add_drone_data()

    temperature: str | float = args.temperature
    try:
        temperature = float(args.temperature)
    except ValueError:
        pass
    analysis = PowerAnalysis(flight, output_dir=args.output_dir)
    version = analysis.run_analysis(
        args.telescope,
        args.wafer_slot,
        store=LabStore(args.lab_root),
        bandpass=args.bandpass,
        solid_angle_sr=args.solid_angle,
        temperature_source=temperature,
        azel_version=args.azel_version,
        save_data=not args.dry_run,
        plot=not args.dry_run and not args.no_plot,
    )
    _print_table(
        "Expected power on detectors (pW)",
        version.power_data["expected_det_power_pw"].describe(),
    )
    state = "saved" if not args.dry_run else "not saved (dry run)"
    print(f"\n{version.version_name} {state}")
    return 0


def _package(args: argparse.Namespace) -> int:
    from pils.analyze.package import DEFAULT_TELESCOPES, FlightPackager

    targets = []
    for target in args.power or []:
        telescope, sep, wafer_slot = target.partition(":")
        if not sep or not telescope or not wafer_slot:
            print(
                f"--power expects TELESCOPE:WAFER_SLOT, got {target}", file=sys.stderr
            )
            return 2
        targets.append((telescope, wafer_slot))

    failed = 0
    for flight in args.flights:
        try:
            packager = FlightPackager.from_flight(flight, output_dir=args.output_dir)
        except (LookupError, FileNotFoundError) as e:
            print(e, file=sys.stderr)
            failed += 1
            continue
        result = packager.run(
            telescopes=args.telescope or DEFAULT_TELESCOPES,
            power_targets=targets,
            lab_root=args.lab_root,
            save=not args.dry_run,
            telescope_source=args.telescope_source,
            rtk_reference=args.rtk_reference,
        )
        print(result.summary())
        if not result.ok:
            failed += 1
    if args.dry_run:
        print("\nNothing saved (dry run)")
    return 1 if failed else 0


def _quicklook(args: argparse.Namespace) -> int:
    from pils.analyze.package import DEFAULT_TELESCOPES
    from pils.analyze.quicklook import QuickLook

    failed = 0
    for flight in args.flights:
        try:
            quicklook = QuickLook.from_flight(flight, output_dir=args.output_dir)
        except (LookupError, FileNotFoundError) as e:
            print(e, file=sys.stderr)
            failed += 1
            continue
        report = quicklook.run(
            telescopes=args.telescope or DEFAULT_TELESCOPES,
            rinex=not args.no_rinex,
            ppk_template=args.ppk,
            telescope_source=args.telescope_source,
            rtk_reference=args.rtk_reference,
        )
        print(f"{quicklook.flight_name}: {len(quicklook.warnings)} warning(s)")
        for warning in quicklook.warnings:
            print(f"  - {warning}")
        print(f"  -> {report}")
    return 1 if failed else 0


def _timing(args: argparse.Namespace) -> int:
    import json

    from pils.analyze.timing import check

    worst = 0
    for flight in args.flights:
        result = check(Path(flight))
        if args.json:
            print(json.dumps({"flight": Path(flight).name, **result}, default=str))
            continue
        print(f"{Path(flight).name}: {result['status']}")
        for c in result["checks"]:
            print(f"  {c['status']:<4}  {c['name']}: {c['detail']}")
        for s in result["sensitivity"]:
            print(
                f"  1 ms is {s['arcsec_per_ms']:.1f} arcsec as {s['telescope']} sees the drone"
                + (
                    f"; the offset left, {s['residual_arcmin']:.1f} arcmin"
                    if s.get("residual_arcmin") is not None
                    else ""
                )
            )
        worst = max(worst, {"bad": 1}.get(result["status"], 0))
    return worst


def _telescope(args: argparse.Namespace) -> int:
    from pils.telescope_pointing import run

    failed = 0
    for flight in args.flights:
        print(Path(flight).name)
        for r in run(Path(flight), args.telescope, args.so_data, save=not args.dry_run):
            print(
                f"  {r.telescope}: {r.status} -- {r.detail}"
                + (f" -> {r.path}" if r.path else "")
            )
            failed += r.status == "failed"
    return 1 if failed else 0


def _migrate(args: argparse.Namespace) -> int:
    from pils.migrate import migrate_lab, migrate_proc

    failed = 0
    for proc in args.proc_dirs:
        # A flight's proc/ or a lab item's proc/
        done = migrate_proc(proc, dry_run=args.dry_run) + migrate_lab(
            proc, dry_run=args.dry_run
        )
        print(
            f"{proc}: {len(done)} revision(s)" + (" to convert" if args.dry_run else "")
        )
        for item in done:
            print(f"  {item}")
        failed += any(item.startswith("FAILED") for item in done)
    return 1 if failed else 0


def _prune(args: argparse.Namespace) -> int:
    from pils.store import prune_versions

    for root in args.proc_dirs:
        removed = prune_versions(root, args.keep, dry_run=args.dry_run)
        verb = "to delete" if args.dry_run else "deleted"
        print(f"{root}: {len(removed)} revision(s) {verb}")
        for path in removed:
            print(f"  {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``pils`` command-line parser."""
    parser = argparse.ArgumentParser(prog="pils", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def outputs(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--output-dir", help="Save results here instead of the data folder"
        )
        p.add_argument("--dry-run", action="store_true", help="Compute without saving")
        p.add_argument("--no-plot", action="store_true", help="Do not save plots")
        p.add_argument(
            "--lab-root", help="Lab data root (default: PILS_LAB_DATA_PATH or STOUT)"
        )

    lab = sub.add_parser("lab", help="Process a lab measurement")
    lab_sub = lab.add_subparsers(dest="kind", required=True)
    for kind, help_text in [
        ("vna", "VNA two-port S parameters (.s2p)"),
        ("beam", "Antenna beam pattern: FWHM and gain"),
        ("mult-diode", "Multiplier output power and diode responsivity"),
    ]:
        p = lab_sub.add_parser(kind, help=help_text)
        p.add_argument(
            "folder", help="Test folder: <lab>/<band>/<category>/<item>/<test_type>"
        )
        p.add_argument(
            "--stem", help="Measurement (YYYYMMDD_HHMMSS); latest if omitted"
        )
        outputs(p)
        if kind == "vna":
            p.add_argument(
                "--corrected",
                action="store_true",
                help="Mismatch-corrected transmission",
            )
        if kind == "beam":
            p.add_argument("--nominal-gain", type=float, help="dBi; default from STOUT")
            p.add_argument(
                "--n-fwhm", type=float, default=1.0, help="Fit half-width in FWHMs"
            )

    power = sub.add_parser("power", help="Expected power on telescope detectors")
    power.add_argument("flight", help="Flight name, e.g. flight_20251201_1515")
    power.add_argument(
        "-t", "--telescope", help="e.g. satp1; default: the flight's primary pointing"
    )
    power.add_argument(
        "-w", "--wafer-slot", help="e.g. ws0; default: the flight's primary pointing"
    )
    power.add_argument(
        "-s", "--bandpass", default="gab", help="Detector setting: gab or SO"
    )
    power.add_argument(
        "--solid-angle", type=float, help="Detector beam solid angle (sr)"
    )
    power.add_argument(
        "--temperature", default="auto", help="auto, lm76, inclinometer or °C"
    )
    power.add_argument("--azel-version", help="Use a saved AZEL version")
    outputs(power)

    package = sub.add_parser(
        "package", help="Sync a flight and save its data products in proc/"
    )
    package.add_argument(
        "flights", nargs="+", help="Flight names (STOUT) or flight folders"
    )
    package.add_argument(
        "-t",
        "--telescope",
        action="append",
        help="AZEL for this telescope (repeatable; default SATP1, SATP2, SATP3)",
    )
    package.add_argument(
        "--power",
        action="append",
        metavar="TELESCOPE:WAFER_SLOT",
        help="Also run the expected-power analysis, e.g. satp1:ws0 (repeatable)",
    )
    package.add_argument(
        "--output-dir",
        help="Write <output-dir>/<flight>/proc/ instead of in the flight folder",
    )
    package.add_argument(
        "--dry-run", action="store_true", help="Compute without saving"
    )
    package.add_argument(
        "--telescope-source",
        choices=["survey", "campaign", "so3g"],
        default=None,
        help="Telescope positions for AZEL: survey = the campaign survey, else "
        "another campaign's; campaign = the campaign survey, else the so3g site; "
        "so3g = the so3g site (sotodlib; 2-3 m off). Default: "
        "$PILS_TELESCOPE_SOURCE, else survey",
    )
    package.add_argument(
        "--rtk-reference",
        choices=["survey", "broadcast"],
        default="survey",
        help="Frame of the drone RTK positions for AZEL: the campaign survey's, where "
        "the telescopes are (default: the base correction added); or the "
        "broadcast DJI base's (the positions as reported, no correction)",
    )
    package.add_argument(
        "--lab-root",
        help="Lab data root for --power (default: PILS_LAB_DATA_PATH or STOUT)",
    )
    telescope = sub.add_parser(
        "telescope",
        help="The SO SATs' own pointing (encoders) during a flight, in proc/telescope/",
    )
    telescope.add_argument("flights", nargs="+", help="Flight folders")
    telescope.add_argument(
        "-t",
        "--telescope",
        action="append",
        help="This SAT only (repeatable; default SATP1, SATP2, SATP3)",
    )
    telescope.add_argument(
        "--so-data",
        help="SO's books (default: <campaigns>/telescope_data/SO/data beside the flight's campaign)",
    )
    telescope.add_argument("--dry-run", action="store_true", help="Read without saving")
    timing = sub.add_parser(
        "timing",
        help="How well a packaged flight's clocks are tied to GPS time, and what an error costs",
    )
    timing.add_argument("flights", nargs="+", help="Flight folders")
    timing.add_argument("--json", action="store_true", help="One JSON line per flight")
    quicklook = sub.add_parser(
        "quicklook", help="Markdown report of a flight's data and their quality"
    )
    quicklook.add_argument(
        "flights", nargs="+", help="Flight names (STOUT) or flight folders"
    )
    quicklook.add_argument(
        "-t",
        "--telescope",
        action="append",
        help="AZEL for this telescope (repeatable; default SATP1, SATP2, SATP3)",
    )
    quicklook.add_argument(
        "--ppk",
        metavar="TEMPLATE",
        help="Also tune this RTKLIB configuration to the data (takes minutes)",
    )
    quicklook.add_argument(
        "--no-rinex",
        action="store_true",
        help="Do not convert and profile the rover and base GNSS recordings",
    )
    quicklook.add_argument(
        "--telescope-source",
        choices=["survey", "campaign", "so3g"],
        default=None,
        help="Telescope positions for AZEL: survey = the campaign survey, else "
        "another campaign's; campaign = the campaign survey, else the so3g site; "
        "so3g = the so3g site (sotodlib; 2-3 m off). Default: "
        "$PILS_TELESCOPE_SOURCE, else survey",
    )
    quicklook.add_argument(
        "--rtk-reference",
        choices=["survey", "broadcast"],
        default="survey",
        help="Frame of the drone RTK positions for AZEL: the campaign survey's, where "
        "the telescopes are (default: the base correction added); or the "
        "broadcast DJI base's (the positions as reported, no correction)",
    )
    quicklook.add_argument(
        "--output-dir",
        help="Write <output-dir>/<flight>/proc/quicklook/ instead of in the flight folder",
    )
    migrate = sub.add_parser(
        "migrate", help="Convert old HDF5 results in proc/ to parquet (once)"
    )
    migrate.add_argument(
        "proc_dirs", nargs="+", help="proc/ folders of flights or lab items"
    )
    migrate.add_argument(
        "--dry-run", action="store_true", help="List what would be converted"
    )
    prune = sub.add_parser(
        "prune", help="Delete old revisions, keeping the newest of each analysis"
    )
    prune.add_argument("proc_dirs", nargs="+", help="proc/ folders (searched)")
    prune.add_argument(
        "--keep", type=int, default=3, help="Revisions to keep in each (default 3)"
    )
    prune.add_argument("--dry-run", action="store_true", help="Only list them")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the ``pils`` command; return the exit status."""
    args = build_parser().parse_args(argv)
    if args.command == "lab":
        return _lab(args)
    if args.command == "package":
        return _package(args)
    if args.command == "quicklook":
        return _quicklook(args)
    if args.command == "timing":
        return _timing(args)
    if args.command == "telescope":
        return _telescope(args)
    if args.command == "migrate":
        return _migrate(args)
    if args.command == "prune":
        return _prune(args)
    return _power(args)


if __name__ == "__main__":
    sys.exit(main())
