# Time Synchronization

Align data from multiple sources with different time bases.

## The Problem

Different data sources use different time references:

| Source | Time Base | Resolution |
|--------|-----------|------------|
| Sensor GPS | UTC (GNSS) | 1 ms |
| Drone (DJI) | Internal tick | 100 ms |
| Drone (ArduPilot) | Boot time | 1 ms |
| Inclinometer | Internal RTC | 10 ms |
| Camera | Frame index | 33 ms (30fps) |

Synchronization is essential for sensor fusion and accurate analysis.

## Synchronizer Overview

```mermaid
flowchart LR
	A[GPS Reference]
    A --> S[NED Coordinates]

    B[Drone GPS]
    C[Litchi GPS]

    B --> S
    C --> S
   

    %% Vertical ordering: Drone above Litchi
    B
    C

    S --> O1[Time Offset: Reference to Litchi/Drone]

    C --> P[Pitch from Litchi]
    D[Inclinometer] --> P

    P --> O2[Time Offset: Inclinometer to Litchi/Drone]

    O2 --> O1
```

## Mathematical Description of the Calculations

### NED Position Correlation

The NED (North-East-Down) method correlates 3D position signals to find time offsets between GPS sources.

#### Step 1: LLA to ENU Conversion

Convert GPS coordinates to local East-North-Up (ENU) frame relative to reference point:

$$
\begin{aligned}
\Delta\text{lat} &= \text{lat}_{\text{target}} - \text{lat}_{\text{ref}} \\
\Delta\text{lon} &= \text{lon}_{\text{target}} - \text{lon}_{\text{ref}} \\
\\
E &= R \cdot \Delta\text{lon} \cdot \cos(\text{lat}_{\text{ref}}) \\
N &= R \cdot \Delta\text{lat} \\
U &= \text{alt}_{\text{target}} - \text{alt}_{\text{ref}}
\end{aligned}
$$

where $R = 6{,}371{,}000$ m (Earth radius)

#### Step 2: Interpolation to Common Timebase

Both GPS sources are interpolated to a common high-rate timebase (default 100 Hz):

$$
\begin{aligned}
t_{\text{common}} &= [t_{\text{start}}, t_{\text{start}} + \Delta t, \ldots, t_{\text{end}}] \\
\Delta t &= \frac{1}{f_{\text{target}}} = \frac{1}{100\text{ Hz}} = 0.01\text{ s}
\end{aligned}
$$

Interpolated signals:
- $E_1(t), N_1(t), U_1(t)$ - Reference GPS in ENU
- $E_2(t), N_2(t), U_2(t)$ - Target GPS in ENU

#### Step 3: Coarse Offset from the Cross-Correlation

The means are removed from each axis, so a constant position difference
between the two receivers (the lever arm between payload and drone antennas)
does not matter:

$$
x(t) = E_1(t) - \overline{E_1}, \quad y(t) = E_2(t) - \overline{E_2}
$$

The cross-correlations of the three axes are summed:

$$
R[k] = \sum_{\text{axes}} \sum_{t} x(t + k\,\Delta t) \cdot y(t)
$$

The peak of $|R[k]|$, refined by a parabola through the three samples around
it, gives the coarse offset $\tau_0 = k_{\text{peak}}\,\Delta t$. The sum runs
over fewer samples at larger lags, which pulls the peak towards zero lag. That
keeps a repeat of the flight pattern from matching, and the bias is removed by
the next step.

#### Step 4: Least-Squares Offset

The offset minimizes the mean-removed residual at the reference samples:

$$
\tau_{\text{offset}} = \arg\min_{\tau}\;
\frac{1}{N} \sum_{i} \left\| \mathbf{r}_i(\tau) - \overline{\mathbf{r}(\tau)} \right\|^2,
\qquad
\mathbf{r}_i(\tau) = \mathbf{p}_1(t_{1,i}) - \mathbf{p}_2(t_{1,i} - \tau)
$$

where $\mathbf{p}_2$ is linearly interpolated from the original target samples.
$\tau$ is scanned in steps of $\Delta t$ over
$\tau_0 \pm \max(2\text{ s}, |\tau_0|)$, and the minimum is refined between
the neighbouring steps.

#### Step 5: Correlation

The reported correlation is the Pearson correlation of the mean-removed
positions after alignment, over all axes (`correlation`) and per axis
(`correlations_enu`). `offsets_enu` are the coarse offsets of each axis.

#### Step 6: Spatial Offset After Time Alignment

After applying time offset, compute residual spatial offset:

$$
\begin{aligned}
t_2' &= t_2 + \tau_{\text{offset}} \\
E_2'(t_1) &= \text{interp}(E_2, t_2', t_1) \\
\\
\Delta E &= \text{mean}(E_2'(t_1) - E_1(t_1)) \\
\Delta N &= \text{mean}(N_2'(t_1) - N_1(t_1)) \\
\Delta U &= \text{mean}(U_2'(t_1) - U_1(t_1)) \\
\\
d_{\text{spatial}} &= \sqrt{\Delta E^2 + \Delta N^2 + \Delta U^2}
\end{aligned}
$$

### Pitch Correlation

#### Step 1: Interpolation to Common Timebase

Both pitch signals interpolated to high rate (100 Hz):

$$
\begin{aligned}
\theta_1(t) &= \text{interp}(\theta_{\text{Litchi}}, t_{\text{Litchi}}, t_{\text{common}}) \\
\theta_2(t) &= \text{interp}(\theta_{\text{Inclinometer}}, t_{\text{Inclinometer}}, t_{\text{common}})
\end{aligned}
$$

#### Step 2: Offset

The same two steps as for positions: coarse offset from the cross-correlation
of the mean-removed pitch, then least squares. A constant pitch bias does not
matter. If the two pitch signals have opposite signs (the peak of the
correlation is negative), the target pitch is flipped first.

#### Step 3: Chained Time Offset

Total time offset to align Inclinometer with GPS payload:

$$
\tau_{\text{Inclinometer→GPS}} = \tau_{\text{Inclinometer→Litchi}} + \tau_{\text{Litchi→GPS}}
$$

This two-stage approach allows synchronization even when Inclinometer and GPS don't share overlapping spatial trajectories, using Litchi gimbal as an intermediate reference.

#### Step 4: Payload Clock

The other payload sensors (ADC, LM76, IMU) are stamped with the payload
computer's clock. Their offset (`offsets["payload_clock"]`, with the method
used) depends on the inclinometer:

- **IMX-5**: its timestamps come from the payload computer, so the
  inclinometer offset applies (`method: "inclinometer"`).
- **Kernel-100**: its time is the log start time plus a sample counter, a
  clock of its own. On flight_20250428_1625 it is 1.05 s from the payload
  clock. The payload IMU gyroscope is aligned to the inclinometer's, axis by
  axis, and the best-correlated axis ties the two clocks
  (`method: "imu_gyro"`).
- **Kernel-100 without a payload IMU**: no offset is applied
  (`method: "none"`, with a warning); in both campaigns with a payload IMU
  the payload clock is within 0.2 s of GPS time.

- **No Litchi gimbal pitch, with LAGER's telemetry and the Matrice 400
  flight record** (`method: "drone_attitude"`): LAGER stamps the drone's
  attitude (`quaternion` topic: roll, pitch, yaw) with the payload
  computer's clock, and the flight record has the same attitude on the
  aircraft's time, whose offset to the reference is its own
  (`flight_record_gps`, or zero when the record is the drone GPS). Matching
  the two (roll, pitch and unwrapped yaw together, correlation at least
  0.9) gives the payload clock's offset
  (`offsets["payload_clock"]`, with `via`, the offset it goes through). It
  includes the telemetry's delay to the payload computer (milliseconds).
  The inclinometer (IMX-5, on the payload clock), the other payload
  sensors, the Alvium camera and the gimbal log take it. On the four
  Matrice 400 flights of 2026-11-28 with LAGER, -0.09 to -0.28 s, the same
  on the three axes within 3 ms (r = 1.000). The telemetry's own offset,
  found from its RTK positions, is 0.3 s larger: it includes their
  latency, so it is not used for the payload clock.
- **No Litchi gimbal pitch otherwise** (no Litchi log, or a log of another
  flight): an inclinometer stamped by the payload computer (IMX-5, 2022
  payload) keeps its time (`offsets["inclinometer"]["method"]:
  "payload_clock"`, with a warning). The inclinometer cannot be matched to
  the drone's attitude itself: the payload hangs below the drone on its
  gimbal and moves differently (correlations of 0.1-0.7, with offsets that
  differ between axes; the gimbal's yaw follows the drone's with a lag of
  0.1-0.5 s).

#### Steps of the payload clock

The payload computer's clock can be set while it records: a computer that
boots before its clock is set (no network yet, no real-time clock) jumps
later. The IMX-5 and LM76 files also have the computer's monotonic clock
(`monotonic_ns`), which does not jump: the steps are where the system time
minus the monotonic time changes by more than
`STEP_THRESHOLD_S` (0.01 s)
([`find_clock_steps`][pils.synchronizer.clock_steps.find_clock_steps], in the
table with the most rows). `Flight.sync` then puts every table stamped by the
payload computer on its clock after the last step, before finding any offset
([`retime`][pils.synchronizer.clock_steps.retime]):

- a table with `monotonic_ns` (IMX-5, LM76): its monotonic time plus the
  final offset, exactly;
- the others (ADC, payload IMU, the Alvium camera, LAGER's telemetry and
  gimbal log): each row by the stretch between two steps its time falls in,
  in the order the rows were written (the camera's frame number). Only rows
  within the overlap of a step back, if written out of order, can be put in
  the wrong stretch.

The steps are in `flight.sync_payload_clock_steps` (`payload_clock_steps` in
the revision's manifest). Of the flights of 2026-11-28 only Flight_007
(flight_20261128_1425) has steps: it booted on November 12, jumped
+1 402 674.312 s (16 days) 25.75 s after boot, and -1.3225 s at 265.9 s,
two minutes after take-off. The ADC, payload IMU and LM76 stopped at the
first step (their watchdogs took the jump for a 16-day silence): their 25 s
are put on the ground before take-off. The IMX-5 and the camera recorded
the whole flight; their first two minutes in the air are put back by
1.32 s.

#### Without a payload GPS

The payload GPS is the reference when it covers at least
[`MIN_REFERENCE_COVERAGE`][pils.flight.sync.MIN_REFERENCE_COVERAGE] of the drone
GPS time. Otherwise the drone GPS (RTK solution
for DJI drones) is the reference (`flight.sync_reference == "drone_gps"`,
saved as `reference` in the revision's manifest): the drone offset is zero
(`method: "reference"`), there is no `reference_gps` table, and the payload
sensors keep the payload computer's time. This is the case for

- 2022 (no payload GPS) and February 2023 (the GPS file holds no data);
- payload GPS files with a few epochs only, or stopped before the flight
  (April 2024 flight_20240429_1601: 2 minutes, an hour away from the
  flight; April 2025 flight_20250428_1524: stops 3 minutes before take-off).

Without the payload GPS the DJI main receiver heights (above mean sea
level) are not converted to the ellipsoid; the RTK heights are ellipsoidal.

`flight.sync_offset_details` keeps every offset with its method and
correlation (`time_offset_details` in the manifest).

!!! warning "Litchi's attitude lags"
    The inclinometer offset comes from Litchi's gimbal pitch. Litchi's
    aircraft yaw lags the drone's flight controller by about 0.19 s
    (flight_20251208_1927), while its position, used for the Litchi offset,
    does not; if the gimbal pitch lags in the same way, the payload timing
    inherits it. On flight_20250428_1625 the payload gyroscope aligned to the
    drone's gives a payload clock 0.5 s from the inclinometer route, but only
    through the gimbal's yaw following (correlation 0.74), so it is not used.

#### Physical Interpretation

- **Time Offset** ($\tau$): Seconds to add to target timestamp to align with reference
- **Correlation** ($\rho$): Quality metric, range [0, 1]
    - $\rho > 0.9$: Excellent
    - $0.7 < \rho < 0.9$: Good
    - $\rho < 0.7$: Questionable
- **Spatial Offset** ($d$): Residual position error after time alignment (should be < 5m for good GPS)

## Resampling

With `common_time=True` every source is resampled on the reference time base
at its rate, by the same rules:

- **Time**: `timestamp` (UNIX seconds) is the only time column. Date and
  time columns, text columns, the other clocks (`unix_time_ms`,
  `timestamp_us`, `timestamp_ns`, `monotonic_ns`, `datetime_relative`), GNSS
  `date`/`time` fields (`rtk_date`, `gps_time`, ...) and `msg_type` are
  dropped; they stay in the raw data.
- **Missing values** are null: outside the time range of a source, and where
  the source has no value.
- **States, flags and counts** hold the last value and keep their type, so
  that a status bit field is never averaged. A column is one by its name
  (any case): it contains `status`, `flag`, `flg`, `state`, `mode` or
  `sats`, has a part starting with `num` or `svn`, or is `is_flying` or
  `week`; booleans too. Examples: `ins_status`, `rtk_pos_flag_0`,
  `gps_num_sv`, `status_rfront`.
- **Angle columns** are interpolated the short way across the wrap: from
  179° to −179° the midpoint is −180°, not 0°. A column is an angle by its
  name: `yaw`, `roll`, `pitch` or `heading` followed by `_deg` (degrees) or
  `_rad` (radians), e.g. `yaw_deg`, `rtk_yaw_deg`, `gimbal_heading_deg`,
  `roll_rad`. The result keeps the range of the input, [−180°, 180°) or
  [0°, 360°).
- **Everything else** is interpolated linearly, as Float64.

| Table | Source | Rate key (default in `pils package`) |
|-------|--------|--------------------------------------|
| `drone` | drone table (DJI RTK solution) | `drone` (100 Hz) |
| `litchi` | Litchi log | `litchi` (100 Hz; the drone rate if not given) |
| `inclinometer` | inclinometer `ins` table | `inclinometer` (100 Hz) |
| `adc`, `lm76`, `imu_<sensor>` | payload sensors | `payload` (100 Hz) |
| `drone_<record>` | DJI `.dat` records | `drone_records` (the drone rate) |
| `telemetry` | LAGER telemetry (Matrice 400/600), when the `.DAT` is the drone table | `telemetry` (the drone rate) |
| `flight_record` | the Matrice 400's app record (`.txt`) | `flight_record` (the drone rate) |
| `gimbal_<message>` | LAGER gimbal log (`mount_orientation`, `raw_imu`, ...) | `gimbal_<message>` (the `drone_records` rate) |
| `reference_gps` | payload GPS, the reference (absent when the drone GPS is) | `reference_gps` (100 Hz) |
| `camera` | camera | its own frame rate |

**Drone sources.** The reference is the payload (on-board) GPS, as before. The
drone table is the `.DAT`; a Matrice 400 has none, so its drone table is LAGER's
telemetry, from the RTK receiver (`rtk_h_ell_m`) or the GNSS receiver
(`gps_h_msl_m`, with the geoid separation as for the `.DAT`), only at the
epochs the receiver reported. When the `.DAT` is the drone table, the telemetry
and the flight record are sources of their own: each has its own offset, found
by correlating its track with the reference GPS (`offsets["telemetry_gps"]`,
`offsets["flight_record_gps"]`), and is saved with its own column names (the
fused and the app's heights have an unknown reference and are not turned into
`h_ell_m`). The gimbal log is stamped by LAGER with the payload computer's
clock, as the telemetry: it takes the payload clock's offset when the drone's
attitude ties it (see [Payload Clock](#step-4-payload-clock)), else the
telemetry's.

The position columns of `drone`, `litchi` and `reference_gps` are
`lat_deg`, `lon_deg` and `h_ell_m` (height above the ellipsoid). `litchi`
also keeps `h_rel_m`, its height above take-off; its `h_ell_m` is that height
plus the first ellipsoidal height of the reference GPS.

`flight.sync_rates` keeps the rates used; `Flight.save` writes them in the
synchronized revision's manifest (`rates`). The raw payload GPS, at its own
2 Hz, is in `raw_data`.

**Drone records** (DJI `.dat`, see [Matrice 600](../api/drones/matrice-600.md)) take the
drone GPS offset, since they are on the same clock. `Flight.sync`
synchronizes `imu_atti_0`, the flight controller attitude, by default, as
`drone_imu_atti_0`; pass `drone_records=[...]` (DJI names such as
`"IMU_ATTI(0)"` work too) or `drone_records="all"` for others.

```python
flight.sync(target_rate={"drone": 100.0}, drone_records=["imu_atti_0", "motor"])
flight.sync_data["drone_imu_atti_0"]  # roll_deg, pitch_deg, yaw_deg, acc_x_g, ...
flight.sync_offsets  # {"drone_gps": 0.233, "litchi_gps": -0.187, "inclinometer": 0.306}
```

`flight.sync_offsets` keeps the detected offsets in seconds; as in the
offsets above, the inclinometer and camera ones are relative to Litchi.
`Flight.save` writes them in the synchronized revision's manifest
(`time_offsets`).
