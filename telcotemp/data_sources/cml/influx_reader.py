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
            with InfluxDBClient(url=self.url, token=self.token, org=self.org) as client:
                result = client.query_api().query_data_frame(
                    org=self.org, query=query
                )
        except Exception as e:
            self.logger.error(f"Error fetching from InfluxDB: {e}")
            return pd.DataFrame()

        frames = result if isinstance(result, list) else [result]
        frames = [frame for frame in frames if isinstance(frame, pd.DataFrame) and not frame.empty]
        if not frames:
            self.logger.warning("No data returned from InfluxDB")
            return pd.DataFrame()

        df = pd.concat(frames, ignore_index=True)
        df = self._pivot_samples(df)
        self.logger.info(f"Fetched {len(df)} CML records")
        return df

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

    def _build_query(self, start_time, end_time):
        """Build Flux query."""
        start_iso = start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = end_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        measurements = " or ".join(
            [f'r["_measurement"] == "{m}"' for m in self.measurements]
        )
        fields = " or ".join([f'r["_field"] == "{f}"' for f in self.fields])

        return f"""
                from(bucket: "{self.bucket}")
                  |> range(start: {start_iso}, stop: {end_iso})
                  |> filter(fn: (r) => {measurements})
                  |> filter(fn: (r) => {fields})
                  |> aggregateWindow(every: {self.window}, fn: mean, createEmpty: false, timeSrc: "_start")
                  |> keep(columns: ["_time", "_measurement", "_field", "_value", "{self.tag_device}"])
                  |> group(columns: [])
            """
