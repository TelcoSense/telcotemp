import json
import warnings
from influxdb_client.client.warnings import MissingPivotFunction
from influxdb_client import InfluxDBClient
import pandas as pd
from telcotemp.data_sources.base import InfluxReader


class CMLInfluxReader(InfluxReader):
    """Read CML data from InfluxDB."""

    def __init__(self, config, logger):
        self.config = config
        self.logger = logger

        influx_cfg = config.get_influx_config("read")
        self.url = influx_cfg["url"]
        self.token = influx_cfg["token"]
        self.org = influx_cfg["org"]
        self.bucket = influx_cfg["bucket"]
        self.measurements = influx_cfg["measurements"]
        self.temperature = influx_cfg["field_temperature"]
        self.signal = influx_cfg["field_signal"]
        self.fields = list(dict.fromkeys([*influx_cfg["fields"], self.temperature, self.signal, "Signal"]))
        self.window = influx_cfg["window"]
        self.tag_device = influx_cfg["tag_device"]

    def read(self, start_time, end_time):
        """Fetch CML data and pivot Temperature_MW + Signal."""
        query = self._build_query(start_time, end_time)

        self.logger.debug(f"Fetching CML data from {start_time} to {end_time}")

        try:
            df = self._query_frame(query)
        except Exception as e:
            self.logger.error(f"Error fetching from InfluxDB: {e}")
            return pd.DataFrame()
        if df.empty:
            self.logger.warning("No data returned from InfluxDB")
            return df

        df = self._pivot_samples(df)
        self.logger.info(f"Fetched {len(df)} CML records")
        return df

    def _query_frame(self, query, timeout_ms=10000):
        with InfluxDBClient(url=self.url, token=self.token, org=self.org, timeout=timeout_ms) as client:
            # Keep long-form samples for duplicate detection in _pivot_samples
            # and for the single-field daily quality scan.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", MissingPivotFunction)
                result = client.query_api().query_data_frame(org=self.org, query=query)
        frames = result if isinstance(result, list) else [result]
        frames = [f for f in frames if isinstance(f, pd.DataFrame) and not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def read_quality_day(self, day):
        """Read a single day's last temperature per UTC hour, without the ML pipeline."""
        query = self._build_query(day, day + pd.Timedelta(days=1), quality=True)
        frame = self._query_frame(query, timeout_ms=60000)
        if frame.empty:
            raise ValueError(f"No temperature history for {day.date()}")
        return frame.rename(columns={
            "_time": "Time", self.tag_device: "IP", "_measurement": "Model",
            "_value": "Temperature_MW",
        })[["Time", "IP", "Model", "Temperature_MW"]]

    def read_historical_quality(self, start, stop, ips, *, hourly):
        """Propagate query failures so a failed scan cannot silently approve data."""
        query = self._build_query(start, stop, hourly=hourly, ips=ips)
        frame = self._query_frame(query, timeout_ms=60000)
        return frame if frame.empty else self._pivot_samples(frame)

    def _pivot_samples(self, df):
        # Keep series distinct through aggregation so competing collectors or
        # interfaces cannot silently overwrite one another in a Flux pivot.
        df = df.rename(columns={"_time": "Time", self.tag_device: "IP",
                                "_measurement": "Model"})
        df["Time"] = pd.to_datetime(df["Time"], utc=True)
        ceragon = df["Model"].isin(["ceragon_ip_20", "ceragon_ip_50"])
        rx = df["_field"].eq("Signal").where(ceragon, df["_field"].eq(self.signal))
        df = df.loc[rx | df["_field"].eq(self.temperature)].copy()
        df["kind"] = df["_field"].eq(self.temperature).map(
            {True: "Temperature_MW", False: "Signal"}
        )
        keys = ["Time", "IP", "Model"]
        df = df.loc[~df.duplicated(keys + ["kind"], keep=False)]
        return (df.pivot(index=keys, columns="kind", values="_value")
                .reindex(columns=["Temperature_MW", "Signal"])
                .rename_axis(columns=None).reset_index())

    def _build_query(self, start_time, end_time, *, quality=False, hourly=False, ips=None):
        """Build Flux query."""
        start_iso = start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = end_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        measurements = " or ".join(
            [f'r["_measurement"] == "{m}"' for m in self.measurements]
        )
        selected = [self.temperature] if quality else self.fields
        fields = " or ".join(f'r["_field"] == "{f}"' for f in selected)
        window, function = ("1h", "last") if quality or hourly else (self.window, "mean")
        cast = "|> toFloat()" if quality or hourly else ""
        device_filter = ""
        if ips is not None:
            devices = json.dumps(list(ips)).replace("$", r"\$")
            device_filter = (
                f'|> filter(fn: (r) => contains(value: r["{self.tag_device}"], set: {devices}))'
            )

        return f"""
                from(bucket: "{self.bucket}")
                  |> range(start: {start_iso}, stop: {end_iso})
                  |> filter(fn: (r) => {measurements})
                  |> filter(fn: (r) => {fields})
                  {device_filter}
                  |> aggregateWindow(every: {window}, fn: {function}, createEmpty: false, timeSrc: "_start")
                  {cast}
                  |> keep(columns: ["_time", "_measurement", "_field", "_value", "{self.tag_device}"])
                  |> group(columns: [])
            """
