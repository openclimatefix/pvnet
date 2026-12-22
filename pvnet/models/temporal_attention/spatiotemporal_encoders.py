"""Encoders which turn satellite and NWP data into a sequence of tokens over time"""

import math
from abc import ABCMeta, abstractmethod

import torch
from torch import nn

from pvnet.models.late_fusion.spatiotemporal_encoders import (
    ResidualConv3dBlock,
    output_shape_after_layers,
)


class SpatiotemporalTokenEncoder(nn.Module, metaclass=ABCMeta):
    """Abstract class for a spatiotemporal encoder which outputs a sequence of tokens over time.

    The encoder will take an input of shape (batch_size, sequence_length, channels, x, y)
    and return an output of shape (batch_size, num_tokens, out_features). The number of tokens
    depends on the encoder's layers, so each subclass must set `num_tokens`.
    """

    num_tokens: int

    def __init__(
        self,
        sequence_length: int,
        in_channels: int,
        image_width_pixels: int,
        image_height_pixels: int,
        out_features: int,
    ):
        """Abstract class for a spatiotemporal encoder which outputs a sequence of tokens over time.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
            image_width_pixels: The size of the image's x dimension.
            image_height_pixels: The size of the image's y dimension.
            out_features: Number of output features per token.
        """
        super().__init__()
        self.out_features = out_features
        self.image_width_pixels = image_width_pixels
        self.image_height_pixels = image_height_pixels
        self.sequence_length = sequence_length
        self.in_channels = in_channels

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""


class Conv3dEncoder(SpatiotemporalTokenEncoder):
    """The original encoding module used in PVNet, adapted to output one token per time step."""

    def __init__(
        self,
        sequence_length: int,
        in_channels: int,
        image_width_pixels: int,
        image_height_pixels: int,
        out_features: int,
        *,
        hidden_channels: int = 32,
        n_conv_layers: int = 4,
        temporal_kernel_size: int = 3,
        spatial_kernel_size: int = 3,
        padding: int | tuple[int, ...] = (1, 0, 0),
        stride: int | tuple[int, ...] = 1,
        fc_hidden_features: int = 128,
    ):
        """The original encoding module used in PVNet, adapted to output one token per time step.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
            image_width_pixels: The size of the image's x dimension.
            image_height_pixels: The size of the image's y dimension.
            out_features: Number of output features per token.
            hidden_channels: Number of channels used in each conv3d layer.
            n_conv_layers: Number of convolution 3d layers that are used.
            temporal_kernel_size: The temporal size of the kernel used in the conv3d layers.
            spatial_kernel_size: The spatial size of the kernel used in the conv3d layers.
            padding: The padding used in the conv3d layers. If an int, the same padding
                is used in all dimensions. The dimensions are (time, space, space)
            stride: The stride used in conv3d layers. If an int, the same stride is used
                in all dimensions
            fc_hidden_features: number of output nodes out of the hidden fully connected layer.
        """

        super().__init__(
            sequence_length, in_channels, image_width_pixels, image_height_pixels, out_features
        )

        if isinstance(padding, int):
            padding = (padding, padding, padding)

        if isinstance(stride, int):
            stride = (stride, stride, stride)

        # Track the (time, x, y) output shape through each conv layer
        kernel_size = (temporal_kernel_size, spatial_kernel_size, spatial_kernel_size)
        cnn_output_shape = output_shape_after_layers(
            (sequence_length, image_width_pixels, image_height_pixels),
            n_conv_layers,
            kernel_size,
            padding,
            stride,
        )

        # Each output time step becomes one token
        self.num_tokens = cnn_output_shape[0]

        # Calculate the size of the output of the 3D convolutional layers at each time step
        cnn_output_size = hidden_channels * math.prod(cnn_output_shape[1:])

        conv_layers = [
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=hidden_channels,
                kernel_size=(temporal_kernel_size, spatial_kernel_size, spatial_kernel_size),
                padding=padding,
                stride=stride,
            ),
            nn.ELU(),
        ]
        for _ in range(n_conv_layers - 1):
            conv_layers += [
                nn.Conv3d(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    kernel_size=(temporal_kernel_size, spatial_kernel_size, spatial_kernel_size),
                    padding=padding,
                    stride=stride,
                ),
                nn.ELU(),
            ]

        self.conv_layers = nn.Sequential(*conv_layers)

        self.fc_layers = nn.Sequential(
            nn.Flatten(start_dim=2, end_dim=-1),
            nn.Linear(in_features=cnn_output_size, out_features=fc_hidden_features),
            nn.ELU(),
            nn.Linear(in_features=fc_hidden_features, out_features=out_features),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""
        # Conv3d expects channels before time: batch_size, channels, sequence_length, x, y
        x = torch.swapaxes(x, 1, 2)
        x = self.conv_layers(x)
        # Move time back before channels so that each time step becomes a token
        x = torch.swapaxes(x, 1, 2)
        return self.fc_layers(x)


class ResidualConv3dEncoder(SpatiotemporalTokenEncoder):
    """3D convolutional network based on ResNet architecture, giving one token per time step.

    The residual blocks are implemented based on the best performing block in [1].

    Sources:
        [1] https://arxiv.org/pdf/1603.05027.pdf
    """

    def __init__(
        self,
        sequence_length: int,
        in_channels: int,
        image_width_pixels: int,
        image_height_pixels: int,
        out_features: int,
        *,
        hidden_channels: int = 32,
        n_res_blocks: int = 4,
        n_res_block_layers: int = 2,
        batch_norm: bool = True,
        dropout_frac: float = 0.0,
    ):
        """3D convolutional network based on ResNet architecture, giving one token per time step.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
            image_width_pixels: The size of the image's x dimension.
            image_height_pixels: The size of the image's y dimension.
            out_features: Number of output features per token.
            hidden_channels: Number of channels in middle hidden layers.
            n_res_blocks: Number of residual blocks to use.
            n_res_block_layers: Number of Conv3D layers used in each residual block.
            batch_norm: Whether to include batch normalisation.
            dropout_frac: Probability of an element to be zeroed in the residual pathways.
        """
        super().__init__(
            sequence_length, in_channels, image_width_pixels, image_height_pixels, out_features
        )

        # Track the (time, x, y) output shape. The convolutions preserve it, so only the pooling
        # after each residual block changes it, halving x and y
        pool_size = (1, 2, 2)
        cnn_output_shape = output_shape_after_layers(
            (sequence_length, image_width_pixels, image_height_pixels),
            n_res_blocks,
            kernel_size=pool_size,
            padding=(0, 0, 0),
            stride=pool_size,
        )

        # Each output time step becomes one token
        self.num_tokens = cnn_output_shape[0]

        # Calculate the size of the output of the 3D convolutional layers at each time step
        cnn_output_size = hidden_channels * math.prod(cnn_output_shape[1:])

        conv_layers = [
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=hidden_channels,
                kernel_size=(3, 3, 3),
                padding=(1, 1, 1),
            ),
        ]

        for _ in range(n_res_blocks):
            conv_layers += [
                ResidualConv3dBlock(
                    in_channels=hidden_channels,
                    n_layers=n_res_block_layers,
                    batch_norm=batch_norm,
                    dropout_frac=dropout_frac,
                ),
                nn.AvgPool3d(kernel_size=pool_size, stride=pool_size),
            ]

        self.conv_layers = nn.Sequential(*conv_layers)

        self.fc_layers = nn.Sequential(
            nn.ELU(),
            nn.Flatten(start_dim=2, end_dim=-1),
            nn.Linear(in_features=cnn_output_size, out_features=out_features),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""
        # Conv3d expects channels before time: batch_size, channels, sequence_length, x, y
        x = torch.swapaxes(x, 1, 2)
        x = self.conv_layers(x)
        # Move time back before channels so that each time step becomes a token
        x = torch.swapaxes(x, 1, 2)
        return self.fc_layers(x)
