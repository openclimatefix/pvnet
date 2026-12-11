"""Encoders for time series inputs such as generation history, solar position and datetimes"""
from abc import ABCMeta, abstractmethod

import torch
from torch import nn


class TimeSeriesEncoder(nn.Module, metaclass=ABCMeta):
    """Abstract class for a time series encoder.

    The encoder will take an input of shape (batch_size, sequence_length, channels) and return an
    output of shape (batch_size, out_features).
    """

    def __init__(
        self,
        sequence_length: int,
        in_channels: int,
        out_features: int,
    ):
        """Abstract class for a time series encoder.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
            out_features: Number of output features.
        """
        super().__init__()
        self.sequence_length = sequence_length
        self.in_channels = in_channels
        self.out_features = out_features

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""


class FlattenEncoder(TimeSeriesEncoder):
    """Passes the time series through unchanged, flattened into a 1D feature vector."""

    def __init__(self, sequence_length: int, in_channels: int):
        """Passes the time series through unchanged, flattened into a 1D feature vector.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
        """
        super().__init__(
            sequence_length=sequence_length,
            in_channels=in_channels,
            out_features=sequence_length * in_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""
        return x.flatten(start_dim=1)


class LinearEncoder(TimeSeriesEncoder):
    """Flattens the time series and applies a single linear layer."""

    def __init__(self, sequence_length: int, in_channels: int, out_features: int):
        """Flattens the time series and applies a single linear layer.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
            out_features: Number of output features.
        """
        super().__init__(sequence_length, in_channels, out_features)
        self.linear = nn.Linear(sequence_length * in_channels, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""
        return self.linear(x.flatten(start_dim=1))
