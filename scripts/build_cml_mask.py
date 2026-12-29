"""Compress the verified hourly export from cml_data_analysis into UTC day masks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build(directory):
    keys = ["link_id", "day", "model"]
    original = pd.read_csv(directory / "daily_masks.csv.gz", usecols=keys + ["hour_mask"])
    original = original.set_index(keys, verify_integrity=True).hour_mask
    if original.index.get_level_values("day").min() != "2025-12-24" or (
        original.index.get_level_values("day").max() != "2026-12-23"
    ):
        raise ValueError("Update the survey bounds and tests before switching inventories")
    result = pd.Series(0, index=original.index, name="hour_mask")
    path = directory / "filtered_2025-12-24_2026-12-24.csv.gz"
    for chunk in pd.read_csv(path, usecols=["link_id", "model", "utc_hour"], chunksize=250000):
        times = pd.to_datetime(chunk.pop("utc_hour"), utc=True)
        chunk["day"] = times.dt.strftime("%Y-%m-%d")
        chunk["bits"] = np.left_shift(1, times.dt.hour.to_numpy(dtype=np.int64))
        if chunk.duplicated(keys + ["bits"]).any():
            raise ValueError("Duplicate link-hour")
        bits = chunk.groupby(keys, sort=False).bits.sum()
        previous = result.loc[bits.index]
        if (previous & bits).any() or (bits & ~original.loc[bits.index]).any():
            raise ValueError("Duplicate or unauthorized link-hour")
        result.loc[bits.index] = previous | bits
    allowed = result[result != 0]
    if sum(int(mask).bit_count() for mask in allowed) != 7283164:
        raise ValueError("Incomplete or changed verified export")
    target = Path(__file__).resolve().parents[1] / "telcotemp/data_sources/cml/allowed_hours.csv.gz"
    allowed.to_csv(target, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
    print(f"Saved {len(allowed)} link-days")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
