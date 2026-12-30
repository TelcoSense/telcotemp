"""Inference for the ten-minute local_lstm checkpoint from TelcoTemp_NN."""
import numpy as np
import torch
from torch import nn


class CalibratedLSTM(nn.Module):
    """Predict a Celsius correction to the calibrated unit temperature."""

    def __init__(self, mapping):
        super().__init__()
        self.mapping = mapping
        self.encoder = nn.LSTM(12, 32, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(50, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    @classmethod
    def load(cls, path, technologies, seq_len, sample_minutes):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("kind") != "lstm"
            or checkpoint.get("calendar") is not True
            or checkpoint.get("steps") != 144
            or checkpoint.get("samples_per_hour") != 6
            or (seq_len, sample_minutes) != (144, 10)
        ):
            raise ValueError("v7_post requires a 144-step ten-minute calendar LSTM")
        mapping = checkpoint["mapping"]
        if (
            technologies != checkpoint["technologies"]
            or len(technologies) != 4
            or set(technologies) != set(mapping["tech"])
        ):
            raise ValueError("v7_post technology order must match the checkpoint")
        model = cls(mapping)
        model.load_state_dict(checkpoint["state"])
        return model

    def static_inputs(self, last):
        # Key on the actual endpoint and observed family, independent of group_col.
        family = last["__technology_key"]
        key = last["Link_ID"].astype("int64").astype(str) + "_" + last["Side"] + "|" + family
        gap = key.map(self.mapping["links"]).fillna(family.map(self.mapping["tech"]))
        base = last["Temperature_MW"].astype(float) - gap
        azimuth = np.deg2rad(last["Azimuth"].astype(float))
        return np.column_stack([
            last["hour_sin"], last["hour_cos"], last["day_sin"], last["day_cos"],
            np.sin(azimuth), np.cos(azimuth), (last["Altitude"].astype(float) - 300) / 100,
            base,
        ]).astype(np.float32)

    def forward(self, history, static, tech_idx):
        base = static[:, -1]
        tech = nn.functional.one_hot(tech_idx, num_classes=4).to(history.dtype)
        delta = (history[:, :, 0] - history[:, -1:, 0]) / 5
        sun = history[:, :, 1]
        # Each recurrent step is one hour of interleaved temperature changes and daylight.
        hourly = torch.stack((delta, sun), dim=-1).reshape(len(history), 24, 12)
        encoded, _ = self.encoder(hourly)
        features = torch.cat([
            tech, static[:, :-1], (base[:, None] - 10) / 10, sun[:, -1:],
            delta[:, [-7, -19, -37]], delta.mean(1, keepdim=True),
            sun.mean(1, keepdim=True), encoded[:, -1],
        ], dim=1)
        return base + self.head(features).flatten()
