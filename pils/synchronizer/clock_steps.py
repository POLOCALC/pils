"""Steps of the payload computer's clock, and the payload tables put back on one clock.

The payload computer stamps its sensors with its system clock, which can
step while it records: a computer that boots with a stale clock (no network
yet, no real-time clock) is set later, at once. Flight_007 of 2026-11-28
booted on November 12: 25.75 s after boot its clock jumped 16 days ahead
(+1 402 674.312 s), and 4 minutes later, in the flight, 1.32 s back.

The IMX-5 and LM76 files also have the computer's monotonic clock
(``monotonic_ns``), which does not step: the steps are where the system
time minus the monotonic time changes (:func:`find_clock_steps`). Every
payload table is then put on the clock as it was after the last step, the
one set last (:func:`retime`): from its monotonic time when it has one;
else (ADC, payload IMU, camera) by the stretch between two steps that each
row's time falls in, in the order the rows were written.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import polars as pl

# A change of the system time minus the monotonic time larger than this
# between two rows is a step (the clocks otherwise move together to the
# microsecond)
STEP_THRESHOLD_S = 0.01
# Rows of a table without a monotonic time this close to the edge of a
# stretch may belong to it (the step comes between two rows of the table
# the steps were found in)
EDGE_S = 0.05


@dataclass(frozen=True)
class ClockStep:
    """A step of the payload computer's clock.

    Attributes
    ----------
    monotonic_s : the monotonic time of the first row after it (s)
    before_s : the system time of the last row before it (UNIX s)
    after_s : the system time of the first row after it (UNIX s)
    size_s : the change of the system time minus the monotonic time (s)
    """

    monotonic_s: float
    before_s: float
    after_s: float
    size_s: float

    def to_dict(self) -> dict[str, float]:
        """Return the step as a dict (for a manifest)."""
        return asdict(self)


def _times(table: pl.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the system and monotonic times of a table's rows (s), or None."""
    if "monotonic_ns" not in table.columns:
        return None
    if "timestamp_ns" in table.columns:
        system = table["timestamp_ns"].cast(pl.Float64).to_numpy() / 1e9
    elif "timestamp" in table.columns:
        system = table["timestamp"].cast(pl.Float64).to_numpy()
    else:
        return None
    return system, table["monotonic_ns"].cast(pl.Float64).to_numpy() / 1e9


def find_clock_steps(table: pl.DataFrame) -> tuple[list[ClockStep], float] | None:
    """Find the steps of the system clock in a table that also has the monotonic time.

    Parameters
    ----------
    table : pl.DataFrame
        Rows in the order they were written, with ``monotonic_ns`` and
        ``timestamp_ns`` (or ``timestamp`` in s).

    Returns
    -------
    (steps, final) or None
        The steps in order and the system time minus the monotonic time after
        the last one (s); None if the table has no monotonic time or no rows.
    """
    times = _times(table)
    if times is None or len(times[0]) == 0:
        return None
    system, monotonic = times
    offset = system - monotonic
    jumps = np.flatnonzero(np.abs(np.diff(offset)) > STEP_THRESHOLD_S)
    steps = [
        ClockStep(
            monotonic_s=float(monotonic[i + 1]),
            before_s=float(system[i]),
            after_s=float(system[i + 1]),
            size_s=float(offset[i + 1] - offset[i]),
        )
        for i in jumps
    ]
    return steps, float(offset[-1])


def _corrections(steps: list[ClockStep]) -> np.ndarray:
    """Return what to add to the system time of each stretch to put it on the final clock.

    With steps 0..n-1, stretch 0 is before step 0, stretch k between steps
    k-1 and k, stretch n after the last: stretch k is behind stretch n by
    the steps k..n-1.
    """
    sizes = np.array([s.size_s for s in steps])
    return np.array([sizes[k:].sum() for k in range(len(steps) + 1)])


def _stretch_by_system_time(system: np.ndarray, steps: list[ClockStep]) -> np.ndarray:
    """Return the stretch of each row from its system time, in the order of the rows.

    Stretch k spans the system times from the first row after step k-1 to
    the last row before step k (the first and last stretches are open). A row may fall in several (a step back makes them overlap) or in
    none (a gap of a step forward): it takes the first it may belong to, but
    never one before the stretch of a row written earlier; a row in none
    takes the nearest.
    """
    n = len(steps)
    start = np.array([-np.inf] + [s.after_s - EDGE_S for s in steps])
    end = np.array([s.before_s + EDGE_S for s in steps] + [np.inf])
    inside = (system[:, None] >= start) & (system[:, None] <= end)  # rows x stretches
    some = inside.any(axis=1)
    first = np.where(some, inside.argmax(axis=1), 0)
    last = np.where(some, n - inside[:, ::-1].argmax(axis=1), 0)
    # outside every stretch: the nearest
    distance = np.minimum(
        np.abs(system[:, None] - start), np.abs(system[:, None] - end)
    )
    nearest = distance.argmin(axis=1)
    first = np.where(some, first, nearest)
    last = np.where(some, last, nearest)
    return np.minimum(np.maximum.accumulate(first), last)


def retime(
    table: pl.DataFrame,
    steps: list[ClockStep],
    final_offset: float,
    time_col: str = "timestamp",
    order_col: str | None = None,
) -> pl.DataFrame:
    """Put a payload table on the clock as it was after the last step.

    Parameters
    ----------
    table : pl.DataFrame
        A table stamped with the payload computer's system clock, in s.
    steps, final_offset :
        From :func:`find_clock_steps`.
    time_col : str
        The time column, replaced.
    order_col : str, optional
        The column giving the order the rows were written (the camera's
        ``frame_num``); by default the rows' order.

    Returns
    -------
    pl.DataFrame
        The table with ``time_col`` on the final clock; unchanged without
        steps.
    """
    if not steps or time_col not in table.columns or table.height == 0:
        return table
    if "monotonic_ns" in table.columns:
        corrected = table["monotonic_ns"].cast(pl.Float64) / 1e9 + final_offset
        return table.with_columns(corrected.alias(time_col))
    order = (
        np.argsort(table[order_col].to_numpy(), kind="stable")
        if order_col is not None and order_col in table.columns
        else np.arange(table.height)
    )
    system = table[time_col].cast(pl.Float64).to_numpy()
    stretch = np.empty(table.height, dtype=int)
    stretch[order] = _stretch_by_system_time(system[order], steps)
    corrected = system + _corrections(steps)[stretch]
    return table.with_columns(pl.Series(time_col, corrected))
