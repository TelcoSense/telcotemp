from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from telcotemp.core.config import AppConfig
from telcotemp.processing.calculation_engine import CalculationEngine, CombinedCalculationEngine
from telcotemp.storage.file_writer import FileWriter
from telcotemp.utils.map_cleanup import MapCleanup
from telcotemp.utils.merge_diagnostics import merge_bias_csvs
from telcotemp.visualization.map_visualizer import MapVisualizer


class OutputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = AppConfig(mode="meteo", config_file="config.ini.dist")
        self.cfg.config["paths"]["output_root"] = str(self.root)
        self.cfg.config["grid"]["save_grids"] = "true"
        self.start = datetime(2024, 12, 31, 23, tzinfo=timezone.utc)
        self.hour = timedelta(hours=1)

    def test_map_and_grid_rollover(self):
        engine = CalculationEngine.__new__(CalculationEngine)
        engine.mode = "meteo"
        engine.config = self.cfg
        engine.logger = Mock()
        engine.ml_cfg = engine.influx_writer = engine.czech_rep = None
        engine.data_source = Mock()
        engine.data_source.supports_ml_prediction.return_value = False
        engine.data_source.get_temperature_column.return_value = "T"
        df = pd.DataFrame({"T": [1, 2, 3]})
        engine.data_source.fetch_data.return_value = df
        engine.data_source.prepare_data.return_value = df
        engine._dedupe_points_for_kriging = Mock(return_value=df)
        x, y = np.mgrid[0:3, 0:3]
        engine._interpolate_with_fallback = Mock(return_value=(x, y, x + y))
        engine.visualizer = MapVisualizer(self.cfg, engine.logger)
        engine.file_writer = FileWriter(self.cfg, engine.logger)
        engine.process_time_range(self.start, self.start + 2 * self.hour, realtime=True)
        for day in ("2024-12/31", "2025-01/01"):
            self.assertEqual(len(list((self.root / "outputs_meteo" / day).glob("*.png"))), 1)
            grid = next((self.root / "saved_grids/meteo" / day).glob("*.npz"))
            with np.load(grid) as data:
                np.testing.assert_array_equal(data["grid_z"], x + y)

        self.cfg.config["paths"]["meteo_dir"] = str(self.root / "flat")
        engine.file_writer.save_dir = str(self.root / "flat")
        engine.process_time_range(self.start, self.start + self.hour)
        self.assertEqual(len(list((self.root / "flat").glob("*.png"))), 1)
        self.assertEqual(len(list((self.root / "flat").glob("*.npz"))), 1)

    @patch("telcotemp.processing.calculation_engine.run_bias_report")
    def test_combined(self, report):
        self.cfg.config["diagnostics"]["enable_bias_report"] = "true"
        engine = CombinedCalculationEngine.__new__(CombinedCalculationEngine)
        engine.config = self.cfg
        engine.logger, engine.cml_engine, engine.meteo_engine = Mock(), Mock(), Mock()
        engine.process_time_range(self.start, self.start + self.hour, realtime=True)
        for worker in (engine.cml_engine, engine.meteo_engine):
            self.assertTrue(worker.process_time_range.call_args.kwargs["realtime"])
        self.assertEqual(report.call_args.kwargs["out_dir"],
                         self.root / "outputs_diagnostics/2024-12/31")
        self.assertEqual(self.cfg.realtime_dir("outputs_cml", self.start.astimezone(
            timezone(timedelta(hours=2)))), self.root / "outputs_cml/2024-12/31")

    def test_cleanup_and_merge(self):
        day = self.root / "2000-01/01"
        day.mkdir(parents=True)
        old = day / "2000-01-01_0000_1.0.png"
        old.touch()
        other = day / "unrelated.png"
        other.touch()
        self.cfg.config["cleanup"]["enabled"] = "true"
        MapCleanup(self.cfg, Mock()).cleanup_directory(self.root, dated=True)
        self.assertFalse(old.exists())
        self.assertTrue(other.exists())
        data = pd.DataFrame({"t10": [self.start] * 2, "ID": ["a", "b"]})
        data.to_csv(day / "bias_20000101_0000-20000101_0100.csv", index=False)
        (day / "bias_summary_20000101.csv").write_text("wrong\n1")
        for _ in range(2):
            merged = merge_bias_csvs(self.root, self.root / "bias_merged.csv")
            self.assertEqual(len(merged), 2)
            self.assertNotIn("wrong", merged)
