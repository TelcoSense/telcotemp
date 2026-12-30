# TelcoTemp

**Version 0.1.0**

TelcoTemp is a command-line runtime for producing hourly air-temperature maps over
the Czech Republic from two operational data sources:

- commercial microwave link (CML) measurements
- meteorological station measurements
- both sources in one combined run

The application fetches time-series data, enriches it with metadata, prepares
model features, predicts CML air temperature with a local PyTorch sequence model,
interpolates temperatures over the Czech Republic, renders transparent PNG maps,
and optionally writes CML point predictions back to InfluxDB.

## Current Runtime

The main entry point is `run.py`. It supports three modes:

- `combined` - default mode; runs CML and meteo processing for each hour.
- `cml` - uses microwave-link measurements and the neural-network inference path.
- `meteo` - uses weather-station temperatures directly.

Continuous processing subtracts 90 minutes from the current UTC time and rounds
down to the hour to get the start of the map interval. At 12:40 UTC it processes
11:00 through 11:59 UTC. The next check is at minute 40. Combined mode considers
meteo available 90 minutes after the hour starts and runs only CML before then.

## Pipeline Overview

### CML Mode

1. Read CML records from InfluxDB using `[influx_read]`.
2. Pivot the CML temperature and signal fields into tabular records.
3. Fetch link metadata from MariaDB/MySQL tables under `cml_metadata`.
4. Attach endpoint coordinates, side, link ID, technology, azimuth, and altitude.
5. Drop rows without required metadata.
6. Remove configured bad links from `[cml] exclude_cmls_path`.
7. Apply CLI selection, the historical mask and paired sample checks.
8. Add daylight, hour, day-of-year, projected coordinates, and DEM elevation.
9. Keep enough lookback history for the selected model sequence length.
10. Build sequence windows and run the configured PyTorch LSTM artifact.
11. Add optional `[ml] bias_offset`.
12. Merge nearby CML endpoints into roof-level points when enabled.
13. Deduplicate near-identical interpolation coordinates.
14. Interpolate the hourly field with regression kriging.
15. Fall back to a regression-only surface if kriging fails numerically.
16. Render a transparent PNG map and optionally write CML point values to InfluxDB.

The CML temperature column after inference is `Predicted_Temperature`.

### Meteo Mode

1. Read meteo records from InfluxDB using `[influx]`.
2. Pivot station fields into `ID` and `Temperature` rows.
3. Fetch station coordinates and elevation from `chmi_metadata.weather_stations`.
4. Drop rows without coordinates.
5. Apply optional CLI station filtering.
6. Transform coordinates to EPSG:3857.
7. Use station temperature directly as `Temperature_Value`.
8. Deduplicate near-identical interpolation coordinates.
9. Interpolate the hourly field with regression kriging.
10. Render a transparent PNG map.

### Combined Mode

Combined mode creates one CML engine and one meteo engine from the same
configuration file. For each hour it either:

- runs CML only if meteo data is not expected to be available yet, or
- runs CML and meteo in parallel threads, then optionally creates diagnostics.

Combined mode does not fuse CML and meteo observations into one interpolation
surface. It produces separate CML and meteo maps and can compare them with the
bias-report diagnostics.

## Repository Layout

- `run.py` - CLI entry point and argument handling.
- `configs/` - runtime configuration template and local `config.ini`.
- `country_data/` - Czech boundary and DEM inputs used for masking/elevation.
- `cml_info/` - CML runtime support files, including excluded link IDs.
- `assets/` - acknowledgement logos used by this README.
- `env_info/` - pip and conda dependency definitions.
- `telcotemp/core/` - configuration loading, logging, and application initialization.
- `telcotemp/data_sources/cml/` - CML Influx reader, metadata lookup, and feature preparation.
- `telcotemp/data_sources/meteo/` - meteo Influx reader, metadata lookup, and preparation.
- `telcotemp/processing/` - hourly processing loops, ML entrypoint, interpolation orchestration, and combined mode.
- `telcotemp/neural/` - local PyTorch sequence inference runtime and model artifacts.
- `telcotemp/geo/` - country loading, DEM handling, masks, and regression kriging.
- `telcotemp/visualization/` - PNG map rendering and color scales.
- `telcotemp/storage/` - optional grid saving and CML Influx write-back.
- `telcotemp/utils/` - daylight/time helpers, diagnostics, cleanup, and merge utilities.

## Installation

Use one of the dependency definitions in `env_info/`.

```bash
pip install -r env_info/requirements.txt
```

Conda environment files are also provided:

- `env_info/environment.yml`
- `env_info/environment_win.yml`
- `env_info/environment_linux.yml`
- `env_info/conda-lock.yml`

The runtime expects access to:

- InfluxDB for CML and/or meteo time-series data.
- MariaDB/MySQL for CML and meteo metadata.
- Local country/elevation files configured in `[paths]`.
- Local neural-network artifacts for CML mode.

## Configuration

Copy the template and fill in local credentials and paths:

```powershell
Copy-Item configs\config.ini.dist configs\config.ini
```

The loader accepts regular UTF-8 and UTF-8 files with a BOM.

Important sections in `configs/config.ini`:

- `[logging]` - log level, rotating log file, and log format.
- `[diagnostics]` - optional CML-versus-meteo bias reports.
- `[paths]` - country boundary, DEM, CML output directory, meteo output directory, color-scale directory, and grid directory.
- `[realtime]` - initial lookback for `--first`.
- `[cleanup]` - daily cleanup of old PNG maps in continuous mode.
- `[visualization]` - map color scale and level settings.
- `[ml]` - CML model artifact selection, sequence grouping, device, batching, roof merge, and bias offset.
- `[cml]` - optional CML link exclusion CSV.
- `[grid]` - interpolation grid size.
- `[interpolation]` - variogram and regression model settings.
- `[location]` - reference location and timezone for daylight features.
- `[mysql]` - MariaDB/MySQL host, port, user, and password.
- `[influx_common]` - shared InfluxDB URL, token, and org for CML read/write sections.
- `[influx]` - meteo InfluxDB source.
- `[influx_read]` - CML InfluxDB source.
- `[influx_write]` - optional CML prediction write-back target.

Both readers label means by the UTC start of each aggregation window.
The CML reader adds the configured temperature and signal fields to the query
and requests `Signal` for Ceragon IP-20 and IP-50. The observed InfluxDB
measurement supplies the model label for quality checks and inference. SQL
supplies the endpoint assignment and location. Keep the aggregation window
equal to the model sample interval.

### CML Model Artifacts

The preferred CML setup is self-contained under `telcotemp/neural/artifacts/`:

- `artifact.yaml`
- one or more `*.pt` checkpoints
- `scaler_bundle.json`

The default template selects the model like this:

```ini
[ml]
artifact_dir = telcotemp/neural/artifacts
model_name = lstm_v6
group_col = cml_id
device = cpu
inference_batch_size = 2048
```

With `artifact.yaml`, architecture settings such as hidden size, number of
layers, dropout, sequence length, sample interval, technology embedding size,
and temporal readout can live in the artifact metadata instead of `config.ini`.

The current bundled artifact metadata defines:

- supported technologies: `1s10`, `ceragon_ip_20`, `summit`, `summit_bt`
- `lstm_gelu`: `seq_len = 36`, `sample_minutes = 10`
- `lstm_v6`: `seq_len = 72`, `sample_minutes = 10`
- [`v7_post`](telcotemp/neural/artifacts/v7_post.md) uses 144 ten-minute readings
  and an endpoint-calibrated LSTM. Its calibration is bundled in `v7_post.pt`.

To switch, change only `[ml] model_name` in `configs/config.ini` and restart
TelcoTemp. Use `model_name = v7_post` for the 24-hour model or
`model_name = lstm_v6` to return to the 12-hour model. Keep `group_col = cml_id`
and the ten-minute input window. Leave architecture and checkpoint overrides unset.
The hourly map schedule stays the same.

The selected technology labels must match metadata produced for the CML rows.
Rows whose technology is not present in the model vocabulary are filtered out
before prediction; they are not mapped to an unknown category.

### CML quality checks

For every ten-minute window, both SQL sides must have one usable observation
from the same radio family. Duplicate field series are rejected. Summit RX
is sign-reversed before validation. Accepted window means span -50 to 100 C
and -110 to -10 dBm inclusive, with Ceragon RX strictly above -99 dBm.
IP-10 measures indoor temperature and is excluded. These checks follow
`cml_data_analysis/filter_rules.json` and `scripts/screen_daily.py`.
A missing window or a radio family change breaks a model sequence. With
`lstm_v6`, a gap can suppress predictions for nearly 12 hours. With
`v7_post`, it can suppress them for nearly 24 hours.

**Historical coverage** runs from 2025-12-24 00:00 UTC up to, but excluding,
2026-12-24 00:00 UTC. During this period the bundled
`telcotemp/data_sources/cml/allowed_hours.csv.gz` also requires a matching
link ID, observed model and UTC hour. Missing entries are denied. Of 1,608
surveyed links, 650 have no permitted hours. The verified export contains
7,283,164 permitted link-hours across 958 links after the constant-sensor
recheck. Bit 0 represents midnight UTC. The file contains no IP addresses.
TelcoTemp still computes its own ten-minute means from InfluxDB. Verify SQL
endpoint assignments against the inventory when replaying old periods.

**Historical calls** assess the requested links once across the requested
UTC interval, including in combined mode and the startup backfill.
The assessment uses additional read-only queries in daily batches. It
does not include the model lookback before the start time. With explicit
link IDs, SQL resolves the selected endpoints for the assessment.

For ranges shorter than 24 hours, the assessment checks the configured
aggregation windows (normally ten minutes). Longer ranges use the last
temperature and signal readings per hour. A link and radio family must
have at least one valid paired observation. The assessment checks SQL
endpoint assignments, valid coordinates, azimuth and altitude, the manual
list, the survey mask where applicable, and the sample rules above.
Repeated jumps and spikes can flag an endpoint on days with 18 valid hours.
Low variation requires at least five well-sampled days. Short steady
periods alone do not establish a stuck sensor.

All maps and diagnostics in the call share the decision. Each fetched
sample still has to pass the normal checks, and inference requires a
complete sequence. A failed InfluxDB assessment query stops the historical
run. The decision is discarded after the call.

Filtering never edits source observations or SQL metadata. The separate
prediction writer can write derived values to the configured output
bucket during historical and continuous runs. Keep `enable_write = false` in `[influx_write]` for file-only processing.

**Continuous runs** also reassess temperature sensors at startup and once
per UTC day by default. These settings belong to the existing CML section.

```ini
[cml]
exclude_cmls_path =
realtime_quality_enabled = true
quality_window_days = 14
quality_refresh_days = 1
```

The screen reads the last temperature in each hour of the previous 14
complete UTC days. It caches daily summaries in memory. A restart reloads
the full window. The next daily refresh normally reads just one new day.
The first map may take longer while the initial queries run.

An endpoint and observed radio family need 18 valid hours per sampled day
and at least 70% of days sampled (10 of 14, minimum five). With less
evidence the periodic check leaves the endpoint to the normal window checks.
The temperature rules adapted from `cml_data_analysis` flag an endpoint if

- daily range is at most 1 ?C on at least 70% of sampled days,
- median daily range is at most 2 ?C and the 5th to 95th percentile spread
  of daily medians is at most 4 ?C, or
- at least 20% of sampled days have four hourly jumps of 12 ?C or more,
  or two isolated spikes of at least 8 ?C returning within 2 ?C.

A flag removes both sides of that link and radio family from the current
prediction and diagnostics, including model history. A later successful
screen can restore them. A failed refresh retains the last successful
decision and retries next hour. With no previous result, only the normal
checks and any manual list apply. This screen does not verify physical
hardware assignments. Historical runs skip the rolling assessment.
The annual decisions never extend outside the survey dates.

For a new survey, follow
`cml_data_analysis/experiments/05_filtering.md`, update the UTC bounds in
`quality.py`, export filename, expected counts and tests, then rebuild.
To reproduce this release from the sibling repository and test offline, run

```powershell
python scripts/build_cml_mask.py ../cml_data_analysis/outputs/filter
python -m unittest discover -s tests
```

**Optional exclusions** apply across all dates, including model lookback.
Leave the setting empty to use only the automatic checks. An existing list
continues to remove links even if the historical mask allows them.

```ini
[cml]
exclude_cmls_path = cml_info/invalid_cmls.csv
```

Use a CSV with a `link_id` column, a first column containing IDs, or a
headerless single column of integer IDs. Missing or unreadable files produce
a warning and processing continues with the automatic checks.

### Interpolation

Spatial interpolation is implemented with regression kriging:

- the regression feature is DEM elevation
- supported regression models are `linear`, `random_forest`, `gradient_boosting`, and `svr`
- `variogram_model` and `nlags` come from `[interpolation]`
- the Czech Republic boundary masks the output grid
- at least three unique valid points are required for interpolation

If the kriging solve fails with a numerical issue such as a singular or
ill-conditioned matrix, the runtime logs a warning and falls back to a
regression-only surface.

### Visualization

Maps are rendered as transparent PNG files with Matplotlib. The output filename
contains the processed hour and the median source temperature used for that map:

```text
YYYY-MM-DD_HHMM_MEDIAN.png
```

Supported `[visualization] scale_mode` values:

- `static_chmi` (default) - 45 fixed color bands matching the CHMI 2 m temperature overlay in `chmi-radar-data`.
- `dynamic` - builds a window around the current map median.
- `static` - legacy wide fixed scale.
- `static_cz` - fixed Czech-focused absolute temperature scale.
- `static_cz_adaptive` - Czech palette with an adaptive display window for better contrast on narrow-range days.

The default applies to CML and meteo maps in both historical and realtime
runs. Bands start at ?50 ?C, then every 2 ?C from ?40 through 46 ?C, with
a final upper edge of 60 ?C. Each band includes its lower edge. For example,
0 ?C through just below 2 ?C uses `#66BF20`. Values beyond the scale use the
nearest end color. Missing cells remain transparent.

For existing installations, set `scale_mode = static_chmi` under
`[visualization]`. Choose `static_cz` to reproduce the previous default.

## Running

Supply both UTC bounds as whole hours in `YYYY-MM-DD HH:00` format. The end is exclusive.

```bash
# Combined mode, continuous processing
python run.py

# Combined mode, backfill and continue hourly
python run.py --first

# Combined mode, process the last seven days once
python run.py --first_run

# Combined mode, explicit UTC time range
python run.py --start_time "2026-01-01 00:00" --end_time "2026-01-02 00:00"

# Combined mode with source-specific filters
python run.py --cml_filter_ids "123,456" --meteo_filter_ids "LKCB,LKKV"

# CML only, explicit UTC time range
python run.py --mode cml --start_time "2026-01-01 00:00" --end_time "2026-01-02 00:00"

# CML only, continuous processing
python run.py --mode cml --continuous

# CML only, last seven days
python run.py --mode cml --first_run

# CML only, selected link IDs
python run.py --mode cml --start_time "2026-01-01 00:00" --end_time "2026-01-01 03:00" --filter_ids "123,456"

# Meteo only, explicit UTC time range
python run.py --mode meteo --start_time "2026-01-01 00:00" --end_time "2026-01-02 00:00"

# Meteo only, selected station IDs
python run.py --mode meteo --start_time "2026-01-01 00:00" --end_time "2026-01-01 03:00" --filter_ids "LKCB,LKKV"
```

Use `python run.py --first` for combined CML and CHMI startup. The initial
range ends after the latest hour that has passed the 90-minute availability
delay. For example, a start at 12:40 UTC includes the 11:00?12:00 map. The
backfill uses one historical CML assessment. Any hours that become available
during the backfill are processed in order before the next hourly wait.
Both phases use the dated output folders.

Set the initial lookback independently of cleanup in `configs/config.ini`.
Positive whole hours and days are supported, for example `12h` or `7d`.
The default is seven days. The legacy `--first_run` alone still processes
the previous seven days once and exits.

```ini
[realtime]
startup_window = 7d
```

Single-source modes accept `--first`, `--first_run`,
`--continuous`, or both `--start_time` and `--end_time`. Combined mode defaults
to continuous processing when no time selector is provided.

## Outputs

Continuous runs (including default combined mode) write each product under
`[paths] output_root`, which defaults to `images`. The month and day come from
the **start of the mapped hour in UTC**, even if processing finishes after
midnight. Directories are created on demand. For example, the last map of
29 December 2026 and its diagnostics go into these directories.

```text
images/
  outputs_cml/2026-12/29/*.png
  outputs_meteo/2026-12/29/*.png
  outputs_diagnostics/2026-12/29/*.csv
  outputs_diagnostics/2026-12/29/*.png
  saved_grids/cml/2026-12/29/*.npz
  saved_grids/meteo/2026-12/29/*.npz
```

Set `output_root` in the existing `[paths]` section of `configs/config.ini`.
Relative product paths are resolved under this root for realtime output.
Absolute product paths override it and still receive the UTC date folders.

```ini
[paths]
output_root = images
cml_dir = outputs_cml
meteo_dir = outputs_meteo
saved_grids_dir = saved_grids
```

Explicit historical ranges and the one-shot `--first_run` keep the flat
product directories, independent of `output_root`. Existing files stay in
place. The rotating log and InfluxDB writes are unaffected.

CML point predictions can be written to InfluxDB when write-back is enabled:

```ini
[influx_write]
measurement = telcotemp
field_temperature = temperature
enable_write = true
```

The writer tags each point by configured CML ID and side and writes
`Predicted_Temperature` at the original row timestamp.

## Diagnostics

Diagnostics run only from combined mode and only when enabled:

```ini
[diagnostics]
enable_bias_report = true
bias_report_dir = outputs_diagnostics
spatial_match_enabled = true
spatial_match_radius_m = 10000
```

Diagnostics reuse the prepared CML history, refetch meteo observations and run
CML prediction with the same CLI selections as the maps. With spatial
matching enabled, each meteo station is compared to the median of nearby CML
points within `spatial_match_radius_m`. With spatial matching disabled, CML and
meteo are compared as global 10-minute medians.

Generated files include:

- `bias_*.csv`
- `bias_summary_*.csv`
- `bias_vs_sun_*.png`
- `bias_vs_hour_*.png`

Run `python -m telcotemp.utils.merge_diagnostics --realtime` to combine dated
reports at the realtime diagnostics root. Omit `--realtime` for historical
reports. Summary CSVs and earlier merged results are excluded.

## Cleanup And Grid Saving

When `[cleanup] enabled = true`, continuous mode checks once per day at UTC hour
`03` and removes old PNG maps from the configured CML and meteo output
directories, including UTC month/day folders. File age is inferred from names matching `YYYY-MM-DD_HHMM_*.png`.

Grid saving is optional and writes compressed NumPy files containing `grid_x`,
`grid_y`, and `grid_z`. Set `[grid] save_grids = true` to enable it.
An explicit `[debug] save_grids` takes precedence.

## Logging And Troubleshooting

The main log file is configured by `[logging] backend_log`, usually `app.log`.
Useful messages to look for:

- prepared CML or meteo row counts
- CML predicted row counts
- CML rows removed by the exclude list
- unsupported technologies filtered before prediction
- interpolation point counts after roof merge and deduplication
- kriging fallback warnings
- InfluxDB read/write errors

Common causes of empty CML maps:

- no CML records returned from InfluxDB for the hour
- missing CML metadata for the returned IP addresses
- missing paired signal or temperature, a denied survey hour, or a sequence gap
- all rows removed by `exclude_cmls_path` or `--filter_ids`
- technologies not present in the selected model artifact vocabulary
- not enough lookback history for the model sequence length
- fewer than three unique points after roof merge and deduplication

Common causes of empty meteo maps:

- no station records returned from InfluxDB
- missing station metadata in `chmi_metadata.weather_stations`
- missing paired signal or temperature, a denied survey hour, or a sequence gap
- all rows removed by `--filter_ids`
- fewer than three unique station points for interpolation

## Acknowledgements

This work was financed through the project "Spatial Air Temperature Monitoring Using Microwave Links Data" (SS07020434), which is co-funded with state support from the Technology Agency of the Czech Republic under the Environment for Life Programme and further funded within the National Recovery Plan from the European Recovery and Resilience Facility.

<p align="center">
  <img src="assets/tacr.png" alt="Technology Agency of the Czech Republic" height="64" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/eu.png" alt="European Union" height="64" />
</p>
