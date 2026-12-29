"""CML quality checks for UTC window-start timestamps."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


START = pd.Timestamp("2025-12-24", tz="UTC")
STOP = pd.Timestamp("2026-12-24", tz="UTC")


@lru_cache(maxsize=1)
def _policy():
    masks = pd.read_csv(Path(__file__).with_name("allowed_hours.csv.gz"))
    masks["day"] = pd.to_datetime(masks["day"], utc=True)
    return masks.set_index(["link_id", "model", "day"], verify_integrity=True)["hour_mask"]


def allowed_hours(df):
    """Outside the survey, rely on runtime checks alone."""
    times = pd.to_datetime(df["Time"], utc=True)
    covered = ((times >= START) & (times < STOP)).to_numpy()
    allowed = ~covered
    if covered.any():
        ts = times[covered]
        keys = pd.MultiIndex.from_arrays([
            df.loc[covered, "Link_ID"], df.loc[covered, "Model"], ts.dt.normalize()
        ])
        bits = _policy().reindex(keys, fill_value=0).to_numpy(dtype=np.int64)
        allowed[covered] = ((bits >> ts.dt.hour.to_numpy()) & 1) != 0
    return allowed


def filter_samples(df):
    """Keep unambiguous, valid A/B pairs from the same observed family."""
    model = df["Model"]
    temp = pd.to_numeric(df["Temperature_MW"], errors="coerce")
    rx = pd.to_numeric(df["Signal"], errors="coerce")
    rx = rx.mask(model.str.startswith("summit"), -rx)
    valid = (
        allowed_hours(df)
        & df["Side"].isin(["A", "B"])
        & model.notna()
        & model.ne("ceragon_ip_10")  # Indoor sensor
        & temp.between(-50, 100)
        & rx.between(-110, -10)
        & ~(model.str.startswith("ceragon") & rx.le(-99))
    )
    out = df.loc[valid].copy()
    out["Temperature_MW"] = temp.loc[valid]
    out["Signal"] = rx.loc[valid]
    out["Technology"] = out["Model"]
    keys = ["Time", "Link_ID"]
    out = out.loc[~out.duplicated(keys + ["Side"], keep=False)]
    return out.loc[out.duplicated(keys + ["Model"], keep=False)].copy()
