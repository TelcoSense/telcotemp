import unittest
from datetime import timedelta

import numpy as np
import pandas as pd

from telcotemp.core.config import AppConfig
from telcotemp.processing.ml_modeling import get_ml_prediction_lookback, temperature_predict


def example(link=1001, family="summit"):
    i = np.arange(144)
    times = pd.date_range("2026-01-01", periods=len(i), freq="10min", tz="UTC")
    return pd.DataFrame(dict(
        Time=times, Hour=times.hour, Day=times.dayofyear, Technology=family,
        Link_ID=link, Side="A", IP=str(link), Temperature_MW=20 + (i % 13) * .25,
        sun=((i >= 36) & (i < 108)).astype(int), Azimuth=98.69, Altitude=241.4,
        Longitude=14., Latitude=50., X=0., Y=0., Elevation=200.,
    ))


class V7PostTests(unittest.TestCase):
    def setUp(self):
        config = AppConfig(mode="cml", config_file="config.ini.dist")
        config.config["ml"]["model_name"] = "v7_post"
        self.cfg = config.get_ml()

    def test_training_reference_and_fallback(self):
        # Expected values from the original TelcoTemp_NN Correction model.
        data = pd.concat([example(), example(999999)], ignore_index=True)
        out = temperature_predict(data, ml_config=dict(self.cfg, inference_batch_size=1))
        np.testing.assert_allclose(
            out.sort_values("Link_ID").Predicted_Temperature,
            [7.552555, 14.666221], atol=1e-4,
        )
        changed = temperature_predict(example(family="1s10"), ml_config=self.cfg)
        self.assertAlmostEqual(changed.Predicted_Temperature.item(), -5.620459, places=4)

    def test_requires_continuous_history_of_same_family(self):
        df = example()
        self.assertTrue(temperature_predict(df.drop(index=24), ml_config=self.cfg).empty)
        df.loc[:12, "Technology"] = "1s10"
        self.assertTrue(temperature_predict(df, ml_config=self.cfg).empty)

    def test_switch_and_filter_output_hour(self):
        df = example()
        start = df.Time.iloc[-1]
        for name, length in [("v7_post", 144), ("lstm_v6", 72), ("lstm_gelu", 36), ("v7_post", 144)]:
            with self.subTest(model=name):
                cfg = dict(self.cfg, model_name=name)
                self.assertEqual(get_ml_prediction_lookback(cfg), timedelta(minutes=10*(length-1)))
                out = temperature_predict(df, ml_config=cfg, prediction_start=start,
                                          prediction_end=start + timedelta(minutes=10))
                self.assertEqual(out.Time.tolist(), [start])
                self.assertTrue(np.isfinite(out.Predicted_Temperature.item()))

    def test_rejects_wrong_window_or_vocabulary(self):
        for invalid in [dict(seq_len=72), dict(technologies=["summit"])]:
            with self.assertRaisesRegex(ValueError, "v7_post"):
                temperature_predict(example(), ml_config=dict(self.cfg, **invalid))
