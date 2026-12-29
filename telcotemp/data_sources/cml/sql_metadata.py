from sqlalchemy import bindparam, text
from telcotemp.data_sources.base import MetadataProvider
import time


class CMLMetadataProvider(MetadataProvider):
    """Fetch CML link metadata from MySQL."""

    def __init__(self, engine, logger):
        self.engine = engine
        self.logger = logger
        self._cache = {}

    def selected_ips(self, link_ids):
        """Limit the historical screening read to the requested SQL links."""
        query = text(
            "SELECT IP_address_A, IP_address_B FROM cml_metadata.links WHERE ID IN :ids"
        ).bindparams(bindparam("ids", expanding=True))
        with self.engine.connect() as conn:
            rows = conn.execute(query, {"ids": list(link_ids)})
            return sorted({ip for row in rows for ip in row if ip})

    def fetch_metadata(self, ips):
        """Fetch metadata for CML IPs."""
        t0 = time.perf_counter()

        # Check cache
        cached = [ip for ip in ips if ip in self._cache]
        missing = [ip for ip in ips if ip not in self._cache]

        self.logger.debug(
            f"Metadata fetch: {len(cached)} cached, {len(missing)} to fetch"
        )

        if missing:
            try:
                self._load_missing(self._query_with_measurement_mapping(), missing)
            except Exception as exc:
                self.logger.warning("Mapped metadata query failed, using fallback: %s", exc)
                try:
                    self._load_missing(self._fallback_query(), missing)
                except Exception as fallback_error:
                    self.logger.error("Error fetching metadata: %s", fallback_error)

        elapsed = time.perf_counter() - t0
        self.logger.debug(f"Metadata fetch completed in {elapsed:.3f}s")

        return {ip: self._cache[ip] for ip in ips if self._cache.get(ip)}

    def _load_missing(self, query, missing):
        found = {}
        with self.engine.connect() as conn:
            query = query.bindparams(bindparam("ips", expanding=True))
            for row in conn.execute(query, {"ips": missing}):
                if row.ip in found:
                    self.logger.warning("Ignoring ambiguous SQL endpoint assignment")
                    found[row.ip] = None
                else:
                    found[row.ip] = dict(row._mapping)
        self._cache.update(found)

    def _query_with_measurement_mapping(self):
        return text(
            """
                SELECT
                    l.ID AS link_id,
                    COALESCE(
                        m.measurement,
                        st.influx_measurement,
                        CAST(l.technology AS CHAR)
                    ) AS technology,
                    x.ip AS ip,
                    x.side AS side,
                    x.azimuth AS azimuth,
                    s.altitude AS altitude,
                    s.X_coordinate AS lon,
                    s.Y_coordinate AS lat
                FROM cml_metadata.links l
                JOIN (
                    SELECT ID, IP_address_A AS ip, 'A' AS side, site_A AS site_id, azimuth_A AS azimuth
                    FROM cml_metadata.links
                    UNION ALL
                    SELECT ID, IP_address_B AS ip, 'B' AS side, site_B AS site_id, azimuth_B AS azimuth
                    FROM cml_metadata.links
                ) x ON x.ID = l.ID
                JOIN cml_metadata.sites s ON s.id = x.site_id
                LEFT JOIN cml_metadata.technologies t ON t.ID = l.technology
                LEFT JOIN cml_metadata.technologies_influx_mapping m ON t.influx_mapping_ID = m.ID
                LEFT JOIN cml_metadata.show_technologies st ON st.ID = l.technology
                WHERE x.ip IN :ips
            """
        )

    def _fallback_query(self):
        return text(
            """
                SELECT
                    l.ID AS link_id,
                    l.technology AS technology,
                    x.ip AS ip,
                    x.side AS side,
                    x.azimuth AS azimuth,
                    s.altitude AS altitude,
                    s.X_coordinate AS lon,
                    s.Y_coordinate AS lat
                FROM cml_metadata.links l
                JOIN (
                    SELECT ID, IP_address_A AS ip, 'A' AS side, site_A AS site_id, azimuth_A AS azimuth
                    FROM cml_metadata.links
                    UNION ALL
                    SELECT ID, IP_address_B AS ip, 'B' AS side, site_B AS site_id, azimuth_B AS azimuth
                    FROM cml_metadata.links
                ) x ON x.ID = l.ID
                JOIN cml_metadata.sites s ON s.id = x.site_id
                WHERE x.ip IN :ips
            """
        )
