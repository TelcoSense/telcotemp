"""Rolling temperature checks based on cml_data_analysis/filter_rules.json."""
import numpy as np
import pandas as pd


def daily_summary(frame):
    """Keep distinct series separate and never count jumps across missing hours."""
    time = pd.to_datetime(frame["Time"], utc=True)
    data = frame.assign(hour=time.dt.hour)
    data = data.loc[~data.duplicated(["IP", "Model", "hour"], keep=False)]
    hourly = data.pivot(index=["IP", "Model"], columns="hour", values="Temperature_MW")
    values = hourly.reindex(columns=range(24)).to_numpy(dtype=float)
    values[(values < -50) | (values > 100)] = np.nan
    enough = np.isfinite(values).sum(axis=1) >= 18
    values = values[enough]
    delta = np.abs(np.diff(values, axis=1))
    spikes = ((delta[:, :-1] >= 8) & (delta[:, 1:] >= 8)
              & (np.abs(values[:, 2:] - values[:, :-2]) <= 2))
    return pd.DataFrame({
        "span": np.nanmax(values, axis=1) - np.nanmin(values, axis=1),
        "level": np.nanmedian(values, axis=1),
        "erratic": ((delta >= 12).sum(axis=1) >= 4) | (spikes.sum(axis=1) >= 2),
    }, index=hourly.index[enough])


def rejected_endpoints(days, *, require_evidence=True):
    samples = pd.concat(days)
    samples["quiet"] = samples["span"] <= 1
    groups = samples.groupby(level=["IP", "Model"])
    variation = groups["level"].quantile(.95) - groups["level"].quantile(.05)
    weak = (groups["span"].median() <= 2) & (variation <= 4)
    low_variation = (groups["quiet"].mean() >= .70) | weak
    # Require at least 70% of days and a minimum of five sampled days.
    supported = groups.size() >= max(5, int(np.ceil(.70 * len(days))))
    if require_evidence and not supported.any():
        raise ValueError("Insufficient sampled days for a temperature assessment")
    erratic = groups["erratic"].mean() >= .20
    # Short historical requests can show repeated jumps in a single sampled day.
    noisy = erratic & (supported if require_evidence else True)
    return set(supported.index[(low_variation & supported) | noisy])


class RealtimeQuality:
    """Cache daily summaries and replace exclusions only after a successful refresh."""

    def __init__(self, config, reader, logger):
        self.enabled = config["realtime_quality_enabled"]
        self.window = config["quality_window_days"]
        self.interval = pd.Timedelta(days=config["quality_refresh_days"])
        self.reader = reader
        self.logger = logger
        self.days = {}
        self.rejected = set()
        self.last_success = None
        self.last_attempt = None

    def refresh(self, start):
        if not self.enabled:
            return
        hour = pd.Timestamp(start).tz_convert("UTC").floor("h")
        stop = hour.normalize()
        if self.last_attempt == hour:
            return
        if self.last_success is not None and stop < self.last_success + self.interval:
            return
        self.last_attempt = hour
        dates = pd.date_range(end=stop, periods=self.window + 1, freq="D")[:-1]
        self.days = {day: self.days[day] for day in dates if day in self.days}
        try:
            for day in dates:
                if day not in self.days:
                    summary = daily_summary(self.reader.read_quality_day(day))
                    if summary.empty:
                        raise ValueError(f"No well-sampled sensors on {day.date()}")
                    self.days[day] = summary
            rejected = rejected_endpoints(list(self.days.values()))
        except Exception as exc:
            self.logger.warning(
                "Realtime CML screen failed (%s). Keeping %d exclusions, last success %s. "
                "Retrying next hour.", exc, len(self.rejected), self.last_success,
            )
            return
        self.rejected = rejected
        self.last_success = stop
        self.logger.info("Realtime CML screen for [%s, %s): %d rejected endpoints",
                         dates[0], stop, len(rejected))

    def apply(self, frame):
        if frame.empty or not self.rejected:
            return frame
        flagged = pd.MultiIndex.from_frame(frame[["IP", "Model"]]).isin(self.rejected)
        # Both endpoints must remain usable. Do not mix different radio families.
        pairs = pd.MultiIndex.from_frame(frame[["Link_ID", "Model"]])
        return frame.loc[~pairs.isin(pairs[flagged])].copy()
