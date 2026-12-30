# v7_post

TelcoTemp estimates outdoor air temperature in °C at each CML endpoint.
This model uses the observed radio family and 24 hours of sensor history.
It requires no live weather station input.

## Selection

In `configs/config.ini`, use the following settings and restart TelcoTemp.

```ini
[ml]
artifact_dir = telcotemp/neural/artifacts
model_name = v7_post
group_col = cml_id
device = cpu
bias_offset = 0
```

Keep the CML Influx window at 10 minutes. Leave model type, window, checkpoint,
technology and scaler overrides unset. To roll back, change only `model_name`
to `lstm_v6`. Check the startup prediction log for the resolved model and checkpoint.
Deploy the Python runtime, manifest and checkpoint together.

## Inputs and calibration

Each estimate needs 144 consecutive ten-minute readings ending at the prediction
time. The first estimate in an hour needs 23 hours and 50 minutes of prior data.
A missing reading or radio-family change restarts the history. This can reduce
map coverage compared with the 72-step v6 model. The map still uses hourly medians.

The base estimate subtracts the training median of unit temperature minus
ČHMÚ temperature for the exact `Link_ID_Side|technology` key. The checkpoint
has 146 such calibrations, each fitted on at least 100 training examples.
Other endpoints use the median for their observed family. Unsupported families
are skipped. A hardware replacement within the same family can leave an obsolete
calibration, so check station residuals after equipment changes.

A single 32-unit LSTM reads 24 hourly blocks of six temperature differences
relative to the latest unit temperature, each paired with a daylight flag.
The dense head combines its output with the calibrated base, one-hot radio
family, cyclic UTC hour and day of year, cyclic azimuth, site altitude, daylight
and temperature trends. Its output is added to the base. The legacy scaler is
unused. A configured `bias_offset` still applies after inference.

## Training and evaluation

The checkpoint is the ten-minute `TelcoTemp_NN/outputs/rebuild/ten_trial/local_lstm.pt`
from epoch 8, trained with seed 42. The dataset combines filtered 2024–2025
legacy exports with 2026 InfluxDB readings near ČHMÚ stations. Historical coverage
is incomplete. The older data used window-end labels and the 2026 data used
window starts. Sequences never span a month boundary during training.

Training used 588,557 windows through July 2026. August–October validation used
77,444 windows. Selection minimized station mean absolute error plus the average
absolute monthly bias. November–December testing used 45,748 endpoint windows
through December 29, sampled every three hours. The comparison aggregates the
same endpoints at each station and time, yielding 15,432 matches at 38 stations.

| Metric in °C | Archived v6 | v7_post |
|---|---:|---:|
| Station mean absolute error | 2.461 | 1.294 |
| Station median absolute error | 2.009 | 0.942 |
| Station mean signed error | −0.018 | +0.115 |
| Mean absolute error of matched network medians | 2.078 | 0.703 |
| Mean absolute error at eight stations withheld from v7_post fitting | 2.703 | 2.218 |

These are retrospective results on matched locations with complete histories.
The dashboard compares two different sets of locations. The December v6 issue
was known during development and the annual quality mask used historical data.
Check coverage and errors on subsequent dates before relying on these results
for the full network.

Checkpoint SHA-256

`1cfbc50ca25816969c5d9d5dfadbe65a13dbf8ecf2fffcc5ced1e97e16d74a69`
