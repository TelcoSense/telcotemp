from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from telcotemp.core.config import AppConfig
from telcotemp.utils.diagnostics import plot_bias_vs_sun, plot_bias_vs_hour


def merge_bias_csvs(bias_dir: str, out_csv: str) -> pd.DataFrame:
    root = Path(bias_dir)
    # Only hourly data, excluding summaries and previous merged reports.
    files = sorted([
        *root.glob("bias_[0-9]*.csv"),
        *root.glob("????-??/??/bias_[0-9]*.csv"),
    ])
    if not files:
        raise FileNotFoundError(f"No bias_*.csv found in: {bias_dir}")

    dfs = []
    for f in files:
        df = pd.read_csv(f)
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)

    if "t10" in out.columns:
        out["t10"] = pd.to_datetime(out["t10"])
        out = out.sort_values("t10")
        out = out.drop_duplicates(subset=["t10", "ID"] if "ID" in out else ["t10"], keep="last")
    else:
        if "Time" in out.columns:
            out["Time"] = pd.to_datetime(out["Time"])
            out = out.sort_values("Time")
            out = out.drop_duplicates(subset=["Time"], keep="last")

    Path(os.path.dirname(out_csv)).mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--realtime", action="store_true", help="Merge dated realtime reports")
    args = parser.parse_args()
    config = AppConfig()
    bias_dir = config.get_diagnostics_config()["bias_report_dir"]
    if args.realtime:
        bias_dir = config.realtime_dir(bias_dir)
    out_dir = bias_dir

    merged_csv = os.path.join(out_dir, "bias_merged.csv")
    df = merge_bias_csvs(bias_dir, merged_csv)

    plot_bias_vs_sun(df, os.path.join(out_dir, "bias_vs_sun_merged.pdf"))
    plot_bias_vs_hour(df, os.path.join(out_dir, "bias_vs_hour_merged.pdf"))

    print(f"Merged rows: {len(df)}")
    print(f"Wrote: {merged_csv}")
    print(f"Wrote: {os.path.join(out_dir, 'bias_vs_sun_merged.pdf')}")
    print(f"Wrote: {os.path.join(out_dir, 'bias_vs_hour_merged.pdf')}")


if __name__ == "__main__":
    main()
