# PILS Examples

- **`flight_data.ipynb`** — everything recorded for one flight and the results stored with it:
  drone (DJI `.DAT` + Litchi, or Matrice 400 `uav_telemetry.bin`), camera, payload GPS / IMU /
  IMX5 inclinometer, `flight.sync()`, and the stored photogrammetry (`PhotogrammetryAnalysis`)
  and EKF (`EKFAnalysis`) versions. Nothing is re-processed.

Running the photogrammetry pipeline itself is in IPA_flight (`IPA_flight/examples/`):
`photogrammetry_supervised.ipynb` for one flight step by step, `photogrammetry.py` for many flights.

## Files

- **`time_sync_explained.ipynb`** - The time synchronization step by step, with one plot per step
- **`loader.ipynb`** - Loading flight data with PathLoader and StoutLoader
- **`gps_comparison_notebook.ipynb`** - GPS data comparison and validation
- **`ppk_stout_analysis.ipynb`** - PPK analysis of flights found through STOUT
- **`quick_azel.ipynb`** - AZEL (azimuth, elevation) of a flight
- **`azel_20251206_1304.csv`** - A sample AZEL output

## Getting Started

```bash
conda activate dm
jupyter notebook loader.ipynb
```

## Quick Example

```python
from pils.flight import Flight
from pils.loader import PathLoader
import polars as pl

# Load flight
loader = PathLoader()
flight = loader.load_single_flight(data_path="/path/to/flight")

# Add sensors
flight.add_sensor_data(['gps', 'imu'])

# Access data
gps_data = flight.raw_data.payload_data.gps
print(gps_data.head())

# Save (parquet: raw/ and sync/rev_*/), and load back
flight.save("output/flight")
flight = Flight.load("output/flight")
```

## Documentation

For complete documentation, see:
- [Online Documentation](https://polocalc.github.io/pils/)
- [Getting Started Guide](../docs/getting-started/index.md)
- [User Guide](../docs/user-guide/index.md)
- [API Reference](../docs/api/index.md)

## Support

- GitHub Issues: https://github.com/polocalc/pils/issues
- Documentation: https://polocalc.github.io/pils/
