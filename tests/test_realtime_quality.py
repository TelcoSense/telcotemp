import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from telcotemp.core.config import AppConfig
from telcotemp.data_sources.cml.influx_reader import CMLInfluxReader
from telcotemp.data_sources.cml.realtime_quality import RealtimeQuality, daily_summary
from telcotemp.processing.calculation_engine import CalculationEngine


START = pd.Timestamp("2026-12-29T04:00Z")
DAY = pd.Timedelta(days=1)


def samples(day, flat=True):
    times = pd.date_range(day, periods=24, freq="h")
    normal = np.arange(24) / 2
    return pd.concat([
        pd.DataFrame(dict(Time=times, IP=ip, Model="summit", Temperature_MW=values))
        for ip, values in [
            ("a", 0 if flat else normal), ("b", normal),
            ("c", np.tile([5, 15], 12)), ("d", normal),
            ("sparse", np.where(normal < 8, 0, np.nan)),
        ]
    ], ignore_index=True)


class RealtimeQualityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AppConfig(mode="cml", config_file="config.ini.dist")
        self.reader = Mock()
        self.reader.read_quality_day.side_effect = samples
        self.screen = RealtimeQuality(self.cfg.get_cml_config(), self.reader, Mock())

    def test_query_and_daily_values(self):
        reader = CMLInfluxReader(self.cfg, Mock())
        day = START.normalize()
        query = reader._build_query(day - DAY, day, quality=True)
        self.assertIn("every: 1h, fn: last", query)
        self.assertIn("stop: 2026-12-29T00:00:00Z", query)
        self.assertNotIn("PrijimanaUroven", query)
        data = samples(day)
        self.assertNotIn(("sparse", "summit"), daily_summary(data).index)
        self.assertTrue(daily_summary(pd.concat([data, data])).empty)

    def test_refresh_incremental_failure_and_recovery(self):
        self.screen.refresh(START)
        expected = {("a", "summit"), ("c", "summit")}
        self.assertEqual(self.screen.rejected, expected)
        self.assertEqual(self.reader.read_quality_day.call_count, 14)
        self.reader.read_quality_day.assert_called_with(START.normalize() - DAY)
        self.screen.refresh(START + pd.Timedelta(hours=1))
        self.assertEqual(self.reader.read_quality_day.call_count, 14)
        self.reader.read_quality_day.side_effect = TimeoutError()
        self.screen.refresh(START + DAY)
        self.screen.refresh(START + DAY)
        self.assertEqual(self.reader.read_quality_day.call_count, 15)
        self.assertEqual(self.screen.rejected, expected)
        self.reader.read_quality_day.side_effect = lambda day: samples(day, flat=False)
        self.screen.refresh(START + DAY + pd.Timedelta(hours=1))
        self.assertEqual(self.reader.read_quality_day.call_count, 16)
        self.screen.refresh(START + 15 * DAY)
        self.assertEqual(self.screen.rejected, {("c", "summit")})
        self.assertEqual(len(self.screen.days), 14)

    def test_realtime_only_and_both_sides(self):
        engine = CalculationEngine.__new__(CalculationEngine)
        engine._reset_cml_buffer()
        engine.ml_lookback = pd.Timedelta(0)
        engine.mode, engine.logger, engine.data_source = "cml", Mock(), Mock()
        engine.data_source.realtime_quality = self.screen
        frame = pd.DataFrame(dict(Time=START, IP=["a", "b", "e", "f"],
                                  Model="summit", Link_ID=[1, 1, 2, 2]))
        engine.data_source.prepare_data.return_value = frame
        end = START + pd.Timedelta(hours=1)
        window = engine._get_prepared_cml_window(START, end, realtime=True)
        self.assertEqual(window.Link_ID.tolist(), [2, 2])
        self.assertEqual(len(engine._get_prepared_cml_window(START, end)), 4)

    def test_disabled_and_cold_start_failure(self):
        self.screen.enabled = False
        self.screen.refresh(START)
        self.reader.read_quality_day.assert_not_called()
        self.screen.enabled = True
        self.reader.read_quality_day.side_effect = TimeoutError()
        self.screen.refresh(START)
        self.assertIsNone(self.screen.last_success)
        self.assertEqual(self.screen.rejected, set())
