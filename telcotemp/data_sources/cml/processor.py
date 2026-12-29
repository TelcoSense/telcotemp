from telcotemp.data_sources.base import DataSource
from .quality import filter_samples
from .realtime_quality import RealtimeQuality, daily_summary, rejected_endpoints
from .influx_reader import CMLInfluxReader
from pyproj import Transformer
from pathlib import Path
import pandas as pd
import numpy as np


class CMLDataSource(DataSource):
    """CML-specific data source implementation."""

    def __init__(self, config, logger, metadata_provider, geo_components):
        super().__init__(config, logger)
        self.influx_reader = CMLInfluxReader(config, logger)
        self.metadata_provider = metadata_provider
        self.realtime_quality = RealtimeQuality(config.get_cml_config(), self.influx_reader, logger)
        self.exclude_cml_ids = self._load_excluded_cml_ids()

        (
            self.geo_proc,
            self.czech_rep,
            self.elevation_data,
            self.transform_matrix,
            self.crs,
        ) = geo_components
        self._to_map_crs = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        self._location = self.config.get_location()

    def _load_excluded_cml_ids(self):
        if not hasattr(self.config, "get_cml_config"):
            return set()

        path_value = self.config.get_cml_config().get("exclude_cmls_path", "").strip()
        if not path_value:
            return set()

        path = Path(path_value)
        if not path.is_absolute():
            config_dir = Path(getattr(self.config, "config_dir", "configs")).resolve()
            candidates = [
                Path.cwd() / path,
                config_dir.parent / path,
                config_dir / path,
            ]
            path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])

        if not path.exists():
            self.logger.warning("Configured CML exclude list does not exist: %s", path)
            return set()

        try:
            excluded = pd.read_csv(path, dtype=str)
            if len(excluded.columns) == 1 and excluded.columns[0].strip().isdigit():
                excluded = pd.read_csv(path, dtype=str, header=None)
        except Exception as exc:
            self.logger.warning("Could not read CML exclude list %s: %s", path, exc)
            return set()

        if excluded.empty:
            return set()

        column = "link_id" if "link_id" in excluded.columns else excluded.columns[0]
        cml_ids = {
            str(value).strip()
            for value in excluded[column].dropna()
            if str(value).strip()
        }
        self.logger.info("Loaded %d excluded CML link IDs from %s", len(cml_ids), path)
        return cml_ids

    def fetch_data(self, start_time, end_time):
        """Fetch CML data from InfluxDB."""
        return self.influx_reader.read(start_time, end_time)

    def _screen_pairs(self, df, filter_ids=None):
        """Validate endpoint metadata, selection, the annual mask and paired samples."""
        if df.empty:
            return df

        # Get unique IPs
        df = df.copy()
        ips = df["IP"].unique().tolist()
        metadata = self.metadata_provider.fetch_metadata(ips)

        metadata_rows = [
            {
                "IP": ip,
                "Latitude": values.get("lat"),
                "Longitude": values.get("lon"),
                "Azimuth": values.get("azimuth"),
                "Altitude": values.get("altitude"),
                "Link_ID": values.get("link_id"),
                "Technology": values.get("technology"),
                "Side": values.get("side"),
            }
            for ip, values in metadata.items()
        ]
        metadata_df = pd.DataFrame.from_records(
            metadata_rows,
            columns=[
                "IP",
                "Latitude",
                "Longitude",
                "Azimuth",
                "Altitude",
                "Link_ID",
                "Technology",
                "Side",
            ],
        )
        df = df.merge(metadata_df, on="IP", how="inner", validate="many_to_one")

        # Drop rows without metadata
        df = df.dropna(subset=["Latitude", "Longitude", "Link_ID"]).copy()
        for column in ("Latitude", "Longitude", "Azimuth", "Altitude"):
            df[column] = pd.to_numeric(df[column], errors="coerce")
        df = df.loc[
            df["Latitude"].between(-90, 90) & df["Longitude"].between(-180, 180)
            & np.isfinite(df["Altitude"]) & df["Azimuth"].between(0, 360)
        ].copy()

        if df.empty:
            self.logger.warning("No data after metadata enrichment")
            return df

        df["Link_ID"] = df["Link_ID"].astype("int64")
        link_ids = df["Link_ID"].astype(str)
        if self.exclude_cml_ids:
            before = len(df)
            df = df[~link_ids.isin(self.exclude_cml_ids)]
            removed = before - len(df)
            if removed:
                self.logger.info(
                    "Excluded %d records from %d configured bad CML link IDs",
                    removed,
                    len(self.exclude_cml_ids),
                )

        if df.empty:
            self.logger.warning("No data after CML exclude-list filtering")
            return df

        # Filter by link_ids if provided
        if filter_ids:
            filter_id_set = {str(fid).strip() for fid in filter_ids if str(fid).strip()}
            df = df[df["Link_ID"].astype(str).isin(filter_id_set)]
            self.logger.info(f"Filtered to {len(df)} records for specified link_ids")

        if df.empty:
            self.logger.warning("No data after specified link_id filtering")
            return df

        before = len(df)
        df = filter_samples(df)
        self.logger.info("CML quality checks retained %d of %d rows", len(df), before)
        return df

    def assess_historical(self, start, end, filter_ids=None):
        """Assess the requested interval once, retaining only compact daily statistics."""
        ips = None
        if filter_ids:
            ids = {int(i) for i in filter_ids if str(i).strip()} - {
                int(i) for i in self.exclude_cml_ids if i.isdigit()
            }
            if not ids:
                return frozenset()
            ips = self.metadata_provider.selected_ips(ids)
            if not ips:
                return frozenset()

        cursor = pd.Timestamp(start).tz_convert("UTC")
        stop = pd.Timestamp(end).tz_convert("UTC")
        hourly = stop - cursor >= pd.Timedelta(days=1)
        summaries = []
        candidates = set()
        endpoint_links = {}
        while cursor < stop:
            until = min(stop, cursor.normalize() + pd.Timedelta(days=1))
            raw = self.influx_reader.read_historical_quality(cursor, until, ips, hourly=hourly)
            pairs = self._screen_pairs(raw, filter_ids)
            if not pairs.empty:
                endpoints = pairs[["IP", "Model", "Link_ID"]].drop_duplicates()
                for ip, model, link in endpoints.itertuples(index=False, name=None):
                    candidates.add((link, model))
                    endpoint_links[ip, model] = (link, model)
                if hourly and until - cursor >= pd.Timedelta(hours=18):
                    summaries.append(daily_summary(pairs))
            cursor = until

        rejected = set()
        if summaries:
            bad = rejected_endpoints(summaries, require_evidence=False)
            rejected = {endpoint_links[key] for key in bad}
        allowed = frozenset(candidates - rejected)
        self.logger.info(
            "Historical CML screen [%s, %s): %d link/model pairs with valid data, %d rejected",
            start, end, len(candidates), len(rejected),
        )
        return allowed

    def prepare_data(self, df, filter_ids=None):
        """Join SQL endpoints, screen paired observations and compute model features."""
        df = self._screen_pairs(df, filter_ids)
        if df.empty:
            return df

        # Add daylight flag
        from telcotemp.utils.time_utils import is_daylight

        df["sun"] = [
            is_daylight(ts, lat, lon, self._location["tz"])
            for ts, lat, lon in zip(
                df["Time"], df["Latitude"], df["Longitude"], strict=False
            )
        ]

        # Add time features
        df["Hour"] = df["Time"].dt.hour
        df["Day"] = df["Time"].dt.dayofyear

        # Transform coordinates to EPSG:3857
        xs, ys = self._to_map_crs.transform(
            df["Longitude"].values, df["Latitude"].values
        )
        df["X"] = xs
        df["Y"] = ys

        # Calculate elevation from DEM for each point
        cols_f, rows_f = (~self.transform_matrix) * (xs, ys)
        # Affine coordinates refer to pixel corners, as in rasterio.rowcol.
        cols_i = np.floor(cols_f).astype(np.int64)
        rows_i = np.floor(rows_f).astype(np.int64)

        # Check bounds
        h, w = self.elevation_data.shape
        in_bounds = (rows_i >= 0) & (rows_i < h) & (cols_i >= 0) & (cols_i < w)

        # Extract elevation values
        elevation = np.full(rows_i.shape, np.nan, dtype=np.float32)
        elevation[in_bounds] = self.elevation_data[
            rows_i[in_bounds], cols_i[in_bounds]
        ].astype(np.float32)

        df["Elevation"] = elevation

        self.logger.info(f"Prepared {len(df)} CML records")
        return df

    def supports_ml_prediction(self):
        """CML supports ML prediction."""
        return True

    def get_temperature_column(self):
        """After ML prediction, temperature is in Predicted_Temperature."""
        return "Predicted_Temperature"
