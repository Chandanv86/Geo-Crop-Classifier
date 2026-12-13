"""
The two time-series networks, in their own module so the inference service
(services/worldcereal_service/crop_model.py) can load trained weights without importing the training
script (which pulls in scikit-learn and matplotlib).

Input to both: (batch, T=27 dekads, C channels), already normalised with the training median / IQR.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TempCNN(nn.Module):
    def __init__(self, c_in, n_cls, T, h=64, drop=0.3):
        super().__init__()
        layers, c = [], c_in
        for _ in range(3):
            layers += [nn.Conv1d(c, h, 5, padding=2), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]
            c = h
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(h * T, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                  nn.Dropout(drop), nn.Linear(256, n_cls))

    def forward(self, x):                       # x: (B, T, C)
        return self.head(self.conv(x.transpose(1, 2)))


class TemporalTransformer(nn.Module):
    def __init__(self, c_in, n_cls, T, d=64, heads=4, layers=3, drop=0.2):
        super().__init__()
        self.emb = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.randn(1, T, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.attn = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, n_cls))

    def forward(self, x):
        h = self.enc(self.emb(x) + self.pos)
        w = torch.softmax(self.attn(h), dim=1)  # attention pooling over time
        return self.head((w * h).sum(1))
