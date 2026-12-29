import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageColor

from telcotemp.core.config import AppConfig
from telcotemp.visualization.map_visualizer import MapVisualizer, TEMPERATURE_COLORS


class TemperatureScaleTests(unittest.TestCase):
    def test_default_and_override(self):
        for mode in ("cml", "meteo"):
            cfg = AppConfig(mode=mode, config_file="config.ini.dist")
            self.assertEqual(cfg.get_visualization()["scale_mode"], "static_chmi")
            del cfg.config["visualization"]["scale_mode"]
            self.assertEqual(cfg.get_visualization()["scale_mode"], "static_chmi")
            cfg.config["visualization"]["scale_mode"] = "static_cz"
            self.assertEqual(MapVisualizer(cfg, logging.getLogger()).scale_mode, "static_cz")

    def test_rendered_bands(self):
        cfg = AppConfig(mode="cml", config_file="config.ini.dist")
        renderer = MapVisualizer(cfg, logging.getLogger())
        edges = [-50, *range(-40, 47, 2), 60]
        values = [-55, *edges[:-1], 60, 65, -0.01, np.nan]
        grid = np.tile(values, (2, 1))
        x, y = np.meshgrid(np.arange(len(values)), [0, 1])
        with TemporaryDirectory() as tmp:
            info = renderer.plot(x, y, grid, None, "bands.png", tmp)
            with Image.open(Path(tmp) / "bands.png") as image:
                pixels = np.asarray(image.convert("RGBA"))
        self.assertEqual((info["vmin"], info["vmax"]), (-50, 60))
        self.assertEqual([entry["level"] for entry in info["colors"]], edges[:-1])
        centers = ((np.arange(len(values)) + .5) * pixels.shape[1] / len(values)).astype(int)
        row = pixels[pixels.shape[0] // 2, centers]
        expected = ["#FFFFFF", *TEMPERATURE_COLORS, "#FFCCE2", "#FFCCE2", "#00FCFF"]
        np.testing.assert_array_equal(row[:-1], [ImageColor.getrgb(c) + (255,) for c in expected])
        self.assertEqual(row[-1, 3], 0)
        self.assertEqual(info["colors"][21], {"level": 0, "color": "#66BF20"})
