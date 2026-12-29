import logging
import unittest

import numpy as np
import pandas as pd

from telcotemp.core.config import AppConfig
from telcotemp.core.initialization import initialize_geographical_processing
from telcotemp.geo.interpolation import SpatialInterpolator
from telcotemp.processing.calculation_engine import CalculationEngine
from unittest.mock import Mock


class MapTests(unittest.TestCase):
    def test_masked_prediction(self):
        cfg = AppConfig(mode="cml", config_file="config.ini.dist")
        geo, country, dem, transform, crs = initialize_geographical_processing(cfg)
        engine = SpatialInterpolator(cfg, logging.getLogger())
        engine.grid_x_points = engine.grid_y_points = 32
        rng = np.random.default_rng(42)
        df = pd.DataFrame(dict(Longitude=rng.uniform(13, 18, 50),
                               Latitude=rng.uniform(49, 51, 50),
                               Predicted_Temperature=rng.normal(size=50)))
        x, y, z = engine.interpolate(df, country, geo, dem, transform, crs)
        np.testing.assert_array_equal(np.isfinite(z), geo.create_mask(country, x, y))

        runtime = CalculationEngine.__new__(CalculationEngine)
        runtime.interpolator = engine
        runtime.geo_proc, runtime.czech_rep = geo, country
        runtime.elevation_data, runtime.transform_matrix, runtime.crs = dem, transform, crs
        runtime.mode, runtime.logger = "cml", Mock()
        engine.interpolate = Mock(side_effect=np.linalg.LinAlgError("Singular matrix"))
        _, _, fallback = runtime._interpolate_with_fallback(df, "Predicted_Temperature")
        np.testing.assert_array_equal(np.isfinite(fallback), np.isfinite(z))
