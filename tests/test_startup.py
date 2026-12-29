from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import Mock, call, patch

from run import Application
from telcotemp.core.config import AppConfig
from telcotemp.processing.calculation_engine import CombinedCalculationEngine


class StartupTests(TestCase):
    def setUp(self):
        self.cfg = AppConfig(config_file="config.ini.dist")
        self.app = Application.__new__(Application)
        self.app.config = self.cfg
        self.app.logger = Mock()
        self.engine = self.app.calculation_engine = Mock()

    def run_cli(self, *args):
        with patch("sys.argv", ["run.py", *args]):
            self.app.run()

    def test_first_defaults_to_combined(self):
        self.run_cli("--first")
        self.engine.data_processing_loop.assert_called_once_with(
            first_run=True, cml_filter_ids=None, meteo_filter_ids=None
        )
        self.engine.process_time_range.assert_not_called()

    def test_combined_preserves_selection(self):
        self.run_cli("--mode", "combined", "--first", "--cml_filter_ids", "1, 2",
                     "--meteo_filter_ids", "ABC")
        self.engine.data_processing_loop.assert_called_once_with(
            first_run=True, cml_filter_ids=["1", "2"], meteo_filter_ids=["ABC"]
        )

    def test_one_shot_commands(self):
        self.run_cli("--first_run")
        a, b = self.engine.process_time_range.call_args.args
        self.assertEqual(b - a, timedelta(days=7))
        self.run_cli("--start_time", "2026-12-01 06:00", "--end_time", "2026-12-01 09:00")
        a, b = self.engine.process_time_range.call_args.args
        self.assertEqual(b - a, timedelta(hours=3))
        self.assertEqual(a.tzinfo, timezone.utc)
        self.engine.data_processing_loop.assert_not_called()

    def test_window_config(self):
        self.cfg.config.remove_section("realtime")
        self.assertEqual(self.cfg.get_startup_window(), timedelta(days=7))
        self.cfg.config["realtime"] = {"startup_window": "12h"}
        self.assertEqual(self.cfg.get_startup_window(), timedelta(hours=12))
        for value in ("0d", "-2h", "2m", ""):
            self.cfg.config["realtime"]["startup_window"] = value
            with self.assertRaises(ValueError):
                self.cfg.get_startup_window()

    @patch("telcotemp.processing.calculation_engine.time.sleep", side_effect=KeyboardInterrupt)
    @patch("telcotemp.processing.calculation_engine.datetime")
    def test_slow_backfill_catches_up_without_overlap(self, clock, sleep):
        engine = CombinedCalculationEngine.__new__(CombinedCalculationEngine)
        engine.config, engine.logger, engine.process_time_range = self.cfg, Mock(), Mock()
        now = datetime(2026, 12, 29, 12, 20, tzinfo=timezone.utc)
        later = now + timedelta(hours=2, minutes=15)
        clock.now.side_effect = [now, later, later]
        with self.assertRaises(KeyboardInterrupt):
            engine.data_processing_loop(first_run=True, cml_filter_ids=["1"])
        cursor = now.replace(hour=11, minute=0)
        filters = dict(cml_filter_ids=["1"], meteo_filter_ids=None)
        self.assertEqual(engine.process_time_range.call_args_list, [
            call(cursor - timedelta(days=7), cursor, dated_output=True, **filters),
            call(cursor, cursor + timedelta(hours=3), realtime=True, **filters),
        ])
        sleep.assert_called_once_with(300)

    @patch("telcotemp.processing.calculation_engine.run_bias_report")
    def test_backfill_uses_dated_paths_and_one_assessment(self, report):
        engine = CombinedCalculationEngine.__new__(CombinedCalculationEngine)
        engine.config, engine.logger = self.cfg, Mock()
        engine.cml_engine, engine.meteo_engine = Mock(), Mock()
        self.cfg.config["diagnostics"]["enable_bias_report"] = "true"
        start = datetime(2024, 12, 31, 23, tzinfo=timezone.utc)
        stop = start + timedelta(hours=2)
        engine.process_time_range(start, stop, dated_output=True)
        engine.cml_engine.data_source.assess_historical.assert_called_once_with(start, stop, None)
        for worker in (engine.cml_engine, engine.meteo_engine):
            self.assertEqual(worker.process_time_range.call_count, 2)
            for args in worker.process_time_range.call_args_list:
                self.assertTrue(args.kwargs["dated_output"])
                self.assertFalse(args.kwargs["realtime"])
        self.assertEqual([c.kwargs["out_dir"].as_posix() for c in report.call_args_list], [
            "images/outputs_diagnostics/2024-12/31", "images/outputs_diagnostics/2025-01/01"
        ])
