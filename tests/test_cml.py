import logging
import unittest
from unittest.mock import Mock, patch
import warnings
from influxdb_client.client.warnings import MissingPivotFunction

import numpy as np
import pandas as pd
from affine import Affine

from telcotemp.core.config import AppConfig
from telcotemp.data_sources.cml.influx_reader import CMLInfluxReader
from telcotemp.data_sources.cml.processor import CMLDataSource
from telcotemp.data_sources.cml.quality import START, STOP, allowed_hours, filter_samples, _policy
from telcotemp.processing.ml_modeling import temperature_predict
from telcotemp.processing.calculation_engine import CalculationEngine


def pair():
    return pd.DataFrame(dict(Time=STOP, Link_ID=608, Model="summit", Side=["A", "B"],
                             Temperature_MW=18, Signal=52))


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AppConfig(mode="cml", config_file="config.ini.dist")

    def test_mask(self):
        masks = _policy()
        self.assertEqual(len(masks), 303867)
        self.assertEqual(sum(int(v).bit_count() for v in masks), 7283164)
        (link, model, date), bits = next(iter(masks[masks < 2**24 - 1].items()))
        frame = pd.DataFrame(dict(Time=pd.date_range(date, periods=24, freq="h"),
                                  Link_ID=link, Model=model))
        self.assertEqual(allowed_hours(frame).tolist(), [bool(bits & (1 << h)) for h in range(24)])
        self.assertFalse(allowed_hours(frame.assign(Model="wrong")).any())
        self.assertFalse(allowed_hours(pair().assign(Time=START)).any())
        self.assertTrue(allowed_hours(pair()).all())

    def test_historical_pair(self):
        frame = pair().assign(Link_ID=1, Model="summit_bt", Time=START)
        self.assertEqual(len(filter_samples(frame)), 2)
        self.assertTrue(filter_samples(frame.assign(Model="summit")).empty)
        self.assertTrue(filter_samples(frame.assign(Link_ID=608)).empty)

    def test_pair_checks(self):
        self.assertEqual(filter_samples(pair()).Signal.tolist(), [-52, -52])
        for bad in (pair().iloc[:1], pair().assign(Signal=[0, 52]),
                    pair().assign(Temperature_MW=[101, 10]),
                    pair().assign(Model="ceragon_ip_20", Signal=[-99, -55]),
                    pd.concat([pair(), pair()], ignore_index=True)):
            self.assertTrue(filter_samples(bad).empty)

    def test_reader(self):
        reader = CMLInfluxReader(self.cfg, logging.getLogger())
        raw = pd.DataFrame(dict(_time=STOP, agent_host="a", _measurement="ceragon_ip_20",
                                _field=["Teplota", "Signal", "PrijimanaUroven"],
                                _value=[22, -50, 0]))
        self.assertEqual(reader._pivot_samples(raw).Signal.item(), -50)
        ambiguous = pd.concat([raw, raw.iloc[[1]]], ignore_index=True)
        self.assertTrue(reader._pivot_samples(ambiguous).Signal.isna().all())
        self.assertIn('timeSrc: "_start"', reader._build_query(START, STOP))

    @patch("telcotemp.data_sources.cml.influx_reader.InfluxDBClient")
    def test_long_form_query_only_filters_pivot_hint(self, client):
        reader = CMLInfluxReader(self.cfg, logging.getLogger())

        def query(**kwargs):
            warnings.warn("long form", MissingPivotFunction)
            warnings.warn("unrelated", RuntimeWarning)
            return pd.DataFrame({"_value": [22]})

        client.return_value.__enter__.return_value.query_api.return_value.query_data_frame.side_effect = query
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            self.assertEqual(reader._query_frame("sample")["_value"].item(), 22)
            warnings.warn("outside query", MissingPivotFunction)
        self.assertEqual([w.category for w in seen], [RuntimeWarning, MissingPivotFunction])

    def test_buffer_reuses_history_and_resets_on_filter_change(self):
        engine = CalculationEngine.__new__(CalculationEngine)
        engine._reset_cml_buffer()
        engine.ml_lookback = pd.Timedelta(minutes=10)
        engine.mode = "cml"
        engine.logger = Mock()
        source = engine.data_source = Mock()
        source.fetch_data.side_effect = lambda a, b: pd.DataFrame(
            dict(Time=pd.date_range(a, b, inclusive="left", freq="10min"), IP="a")
        )
        source.prepare_data.side_effect = lambda df, ids: df
        hour = pd.Timedelta(hours=1)
        engine._get_prepared_cml_window(STOP, STOP + hour, ["1"])
        for _ in range(2):
            window = engine._get_prepared_cml_window(STOP + hour, STOP + 2 * hour, ["1"])
            self.assertEqual(len(window), 7)
        self.assertEqual(source.fetch_data.call_count, 2)
        source.fetch_data.assert_called_with(STOP + hour, STOP + 2 * hour)
        engine._get_prepared_cml_window(STOP + hour, STOP + 2 * hour, ["2"])
        source.fetch_data.assert_called_with(STOP + hour - engine.ml_lookback, STOP + 2 * hour)

    def test_model_and_gap(self):
        provider = Mock()
        provider.fetch_metadata.return_value = {
            side: dict(lat=50.8, lon=14.9, azimuth=180, altitude=300,
                       link_id=608, technology="old", side=side) for side in "AB"
        }
        geo = (None, None, np.arange(4).reshape(2, 2), Affine.translation(14, 50), "EPSG:4326")
        source = CMLDataSource(self.cfg, logging.getLogger(), provider, geo)
        raw = pd.concat([pair().assign(Time=t) for t in
                         pd.date_range(STOP, periods=72, freq="10min")], ignore_index=True)
        raw = raw.rename(columns={"Side": "IP"}).drop(columns="Link_ID")
        prepared = source.prepare_data(raw, ["608"])
        self.assertTrue((prepared.Elevation == 0).all())
        predicted = temperature_predict(prepared, ml_config=self.cfg.get_ml())
        self.assertEqual(len(predicted), 2)
        self.assertTrue(np.isfinite(predicted.Predicted_Temperature).all())
        self.assertTrue(temperature_predict(prepared.drop(index=[10, 11]),
                                            ml_config=self.cfg.get_ml()).empty)
