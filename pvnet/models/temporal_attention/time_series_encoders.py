"""Encoders which turn time series such as generation history into a sequence of tokens"""

from abc import ABCMeta, abstractmethod

import torch
import torch.nn.functional as F
from torch import nn


class TimeSeriesTokenEncoder(nn.Module, metaclass=ABCMeta):
    """Abstract class for a time series encoder which outputs a sequence of tokens over time.

    The encoder will take an input of shape (batch_size, sequence_length, channels) and return an
    output of shape (batch_size, num_tokens, out_features). The number of tokens depends on the
    encoder's layers, so each subclass must set `num_tokens`.
    """

    num_tokens: int

    def __init__(
        self,
        sequence_length: int,
        in_channels: int,
        out_features: int,
    ):
        """Abstract class for a time series encoder which outputs a sequence of tokens over time.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
            out_features: Number of output features per token.
        """
        super().__init__()
        self.sequence_length = sequence_length
        self.in_channels = in_channels
        self.out_features = out_features

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""


class LinearPatchEncoder(TimeSeriesTokenEncoder):
    """Splits the time series into patches and projects each patch linearly into a token.

    This is a simplified version of the patching in PatchTST [1]. Unlike PatchTST, all the channels
    within a patch are projected into the same token.

    Sources:
        [1] https://arxiv.org/abs/2211.14730
    """

    def __init__(
        self,
        sequence_length: int,
        in_channels: int,
        out_features: int,
        *,
        patch_length: int,
        stride: int,
    ):
        """Splits the time series into patches and projects each patch linearly into a token.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
            out_features: Number of output features per token.
            patch_length: Number of time steps in each patch.
            stride: Number of time steps between the starts of consecutive patches.
        """
        super().__init__(sequence_length, in_channels, out_features)

        if sequence_length < patch_length:
            raise ValueError(
                f"sequence_length ({sequence_length}) must be at least patch_length "
                f"({patch_length})"
            )

        # Pad the start of the series with zeros so that the last patch ends at the last time
        # step. The padding is the same for every sample, so the padded steps are always the same
        # positions of the first patch, and zeros add nothing to its projection.
        self.padding = -(sequence_length - patch_length) % stride
        self.num_tokens = (sequence_length + self.padding - patch_length) // stride + 1

        # A convolution with the patch length as its kernel size, strided by the patch stride,
        # applies the same linear projection to each patch
        self.patch_projection = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_features,
            kernel_size=patch_length,
            stride=stride,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""
        # Conv1d expects channels before time: batch_size, channels, sequence_length
        x = torch.swapaxes(x, 1, 2)
        x = F.pad(x, (self.padding, 0))
        x = self.patch_projection(x)
        # Shape: batch_size, num_tokens, out_features
        return torch.swapaxes(x, 1, 2)
