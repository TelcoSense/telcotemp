from datetime import timedelta
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from telcotemp.core.config import AppConfig
from telcotemp.data_sources.cml.influx_reader import CMLInfluxReader
from telcotemp.data_sources.cml.processor import CMLDataSource
from telcotemp.processing.calculation_engine import CalculationEngine, CombinedCalculationEngine


START = pd.Timestamp("2026-12-25", tz="UTC")
HOUR = timedelta(hours=1)


class HistoricalTests(unittest.TestCase):
    def setUp(self):
        self.source = CMLDataSource.__new__(CMLDataSource)
        self.source.logger = Mock()
        self.source.exclude_cml_ids = set()
        self.source.metadata_provider = Mock()
        self.source.metadata_provider.selected_ips.return_value = ["a", "b"]
        self.source.metadata_provider.fetch_metadata.return_value = {
            ip: dict(link_id=link, side=side, lat=50., lon=14., altitude=300., azimuth=90.)
            for ip, link, side in [("a", 1, "A"), ("b", 1, "B"), ("c", 2, "A"), ("d", 2, "B")]
        }
        self.source.influx_reader = Mock()
        self.source.influx_reader.read_historical_quality.side_effect = self.samples

    @staticmethod
    def samples(start, end, ips, *, hourly):
        times = pd.date_range(start, end, freq="h" if hourly else "10min", inclusive="left")
        return pd.concat([
            pd.DataFrame(dict(Time=times, IP=ip, Model="summit", Signal=52,
                              Temperature_MW=0 if ip == "a" else times.hour / 2))
            for ip in "abcd"
        ], ignore_index=True)

    def test_scan_query_limits_devices_and_uses_both_fields(self):
        reader = CMLInfluxReader(AppConfig(mode="cml", config_file="config.ini.dist"), Mock())
        reader._query_frame = Mock(return_value=pd.DataFrame())
        reader.read_historical_quality(START, START + HOUR, ["a", "b"], hourly=False)
        query = reader._query_frame.call_args.args[0]
        self.assertIn('contains(value: r["agent_host"], set: ["a", "b"])', query)
        self.assertIn("10m, fn: mean", query)
        self.assertIn("Teplota", query)
        self.assertIn("PrijimanaUroven", query)
        reader.read_historical_quality(START, START + 24 * HOUR, None, hourly=True)
        self.assertIn("1h, fn: last", reader._query_frame.call_args.args[0])

    def test_empty_selection_never_expands_to_all_links(self):
        self.source.exclude_cml_ids = {"1"}
        self.assertFalse(self.source.assess_historical(START, START + HOUR, ["1"]))
        self.source.influx_reader.read_historical_quality.assert_not_called()

    def test_selected_subday_bounds_and_metadata(self):
        start = START + 23 * HOUR
        end = start + 2 * HOUR
        self.assertEqual(self.source.assess_historical(start, end, ["1"]), {(1, "summit")})
        self.source.metadata_provider.selected_ips.assert_called_once_with({1})
        calls = self.source.influx_reader.read_historical_quality.call_args_list
        self.assertEqual([c.args[:2] for c in calls], [(start, start + HOUR), (start + HOUR, end)])
        self.assertTrue(all(c.args[2] == ["a", "b"] and not c.kwargs["hourly"] for c in calls))
        self.source.metadata_provider.fetch_metadata.return_value["b"]["lat"] = 102
        self.assertFalse(self.source.assess_historical(start, end, ["1"]))

    def test_long_range_rejects_flat_pair_but_short_range_does_not_inherit_it(self):
        self.assertEqual(self.source.assess_historical(START, START + 120 * HOUR), {(2, "summit")})
        self.assertEqual(self.source.assess_historical(START, START + HOUR),
                         {(1, "summit"), (2, "summit")})

    def test_failed_query_is_not_an_unfiltered_run(self):
        self.source.influx_reader.read_historical_quality.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.source.assess_historical(START, START + HOUR)

    @patch("telcotemp.processing.calculation_engine.run_bias_report")
    def test_combined_screens_once_and_shares_decision(self, report):
        engine = CombinedCalculationEngine.__new__(CombinedCalculationEngine)
        engine.logger, engine.cml_engine, engine.meteo_engine = Mock(), Mock(), Mock()
        engine.config = Mock()
        engine.config.get_diagnostics_config.return_value = dict(
            enable_bias_report=True, bias_report_dir="unused",
            spatial_match_enabled=True, spatial_match_radius_m=10000)
        scan = engine.cml_engine.data_source.assess_historical
        scan.return_value = frozenset({(1, "summit")})
        engine.process_time_range(START, START + 3 * HOUR, ["1"])
        scan.assert_called_once_with(START, START + 3 * HOUR, ["1"])
        for worker in (engine.cml_engine.process_time_range, report):
            self.assertEqual(worker.call_count, 3)
            for call in worker.call_args_list:
                self.assertIs(call.kwargs["historical_pairs"], scan.return_value)

    def test_standalone_screen_once_and_filter_buffer(self):
        engine = CalculationEngine.__new__(CalculationEngine)
        engine._reset_cml_buffer()
        engine.ml_lookback = timedelta(0)
        engine.mode, engine.logger, engine.data_source = "cml", Mock(), Mock()
        engine.ml_cfg = {"model_name": "test"}
        source = engine.data_source
        source.assess_historical.return_value = frozenset({(2, "summit")})
        def fetch(a, b):
            return self.samples(a, b, None, hourly=True).assign(Link_ID=[1, 1, 2, 2])
        source.fetch_data.side_effect = fetch
        source.prepare_data.side_effect = lambda frame, ids: frame
        with patch("telcotemp.processing.calculation_engine.temperature_predict",
                   return_value=pd.DataFrame()) as predict:
            engine.process_time_range(START, START + 2 * HOUR)
        source.assess_historical.assert_called_once_with(START, START + 2 * HOUR, None)
        engine.logger.exception.assert_not_called()
        self.assertEqual(predict.call_count, 2)
        for call in predict.call_args_list:
            self.assertEqual(call.args[0].Link_ID.tolist(), [2, 2])
        self.assertEqual(len(engine._cml_buffer), 4)
