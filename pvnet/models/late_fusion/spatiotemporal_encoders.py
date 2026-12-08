"""Encoders for spatiotemporal inputs such as satellite and NWP data"""

import math
from abc import ABCMeta, abstractmethod

import torch
from torch import nn


class SpatiotemporalEncoder(nn.Module, metaclass=ABCMeta):
    """Abstract class for a spatiotemporal encoder, used for NWP and satellite inputs.

    The encoder will take an input of shape (batch_size, sequence_length, channels, x, y)
    and return an output of shape (batch_size, out_features).
    """

    def __init__(
        self,
        sequence_length: int,
        in_channels: int,
        image_width_pixels: int,
        image_height_pixels: int,
        out_features: int,
    ):
        """Abstract class for a spatiotemporal encoder, used for NWP and satellite inputs.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
            image_width_pixels: The size of the image's x dimension.
            image_height_pixels: The size of the image's y dimension.
            out_features: Number of output features.
        """
        super().__init__()
        self.out_features = out_features
        self.image_width_pixels = image_width_pixels
        self.image_height_pixels = image_height_pixels
        self.sequence_length = sequence_length
        self.in_channels = in_channels

    @abstractmethod
    def forward(self):
        """Run model forward"""


def _output_shape_after_layers(
    input_shape: tuple[int, ...],
    n_layers: int,
    kernel_size: tuple[int, ...],
    padding: tuple[int, ...],
    stride: tuple[int, ...],
) -> tuple[int, ...]:
    """Calculate the (time, x, y) output shape after a stack of identical Conv3d or pooling layers.

    Raises:
        ValueError: If any layer would output an empty dimension.
    """
    output_shape = input_shape
    for i in range(n_layers):
        output_shape = tuple(
            (n + 2 * p - k) // s + 1
            for n, k, p, s in zip(output_shape, kernel_size, padding, stride)
        )
        if min(output_shape) < 1:
            raise ValueError(
                f"Input (time, x, y) shape {input_shape} is too small for {n_layers} layers with "
                f"kernel_size={kernel_size}, padding={padding} and stride={stride}: layer {i + 1} "
                f"would output shape {output_shape}"
            )
    return output_shape


class ResidualConv3dBlock(nn.Module):
    """Residual block of 'full pre-activation' similar to the block in figure 4(e) of [1].

    This was the best performing residual block tested in the study. This implementation differs
    from that block just by using LeakyReLU activation to avoid dead neurons, and by including
    optional dropout in the residual branch. This is also a 3D fully connected layer residual block
    rather than a 2D convolutional block.

    Sources:
        [1] https://arxiv.org/pdf/1603.05027.pdf
    """

    def __init__(
        self,
        in_channels: int,
        *,
        n_layers: int,
        batch_norm: bool,
        dropout_frac: float,
    ):
        """Residual block of 'full pre-activation' similar to the block in figure 4(e) of [1].

        Sources:
            [1] https://arxiv.org/pdf/1603.05027.pdf

        Args:
            in_channels: Number of input channels.
            n_layers: Number of layers in residual pathway.
            batch_norm: Whether to use batchnorm
            dropout_frac: Probability of an element to be zeroed.
        """
        super().__init__()

        layers = []
        for _ in range(n_layers):
            if batch_norm:
                layers.append(nn.BatchNorm3d(in_channels))
            if dropout_frac>0:
                layers.append(nn.Dropout3d(p=dropout_frac))
            layers += [
                nn.LeakyReLU(),
                nn.Conv3d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    kernel_size=(3, 3, 3),
                    padding=(1, 1, 1),
                ),
            ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""
        return self.layers(x) + x


class Conv3dEncoder(SpatiotemporalEncoder):
    """This is the original encoding module used in PVNet, with a few minor tweaks."""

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
        """This is the original encoding module used in PVNet, with a few minor tweaks.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
            image_width_pixels: The size of the image's x dimension.
            image_height_pixels: The size of the image's y dimension.
            out_features: Number of output features.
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
        cnn_output_shape = _output_shape_after_layers(
            (sequence_length, image_width_pixels, image_height_pixels),
            n_conv_layers,
            kernel_size,
            padding,
            stride,
        )

        # Calculate the size of the output of the 3D convolutional layers
        cnn_output_size = hidden_channels * math.prod(cnn_output_shape)

        layers = [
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
            layers += [
                nn.Conv3d(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    kernel_size=(temporal_kernel_size, spatial_kernel_size, spatial_kernel_size),
                    padding=padding,
                    stride=stride,
                ),
                nn.ELU(),
            ]

        layers += [
            nn.Flatten(start_dim=1, end_dim=-1),
            nn.Linear(in_features=cnn_output_size, out_features=fc_hidden_features),
            nn.ELU(),
            nn.Linear(in_features=fc_hidden_features, out_features=out_features),
            nn.ELU(),
        ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""
        # Conv3d expects channels before time: batch_size, channels, sequence_length, x, y
        x = torch.swapaxes(x, 1, 2)
        return self.layers(x)


class ResidualConv3dEncoder(SpatiotemporalEncoder):
    """3D convolutional network based on ResNet architecture.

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
        """3D convolutional network based on ResNet architecture.

        Args:
            sequence_length: The time sequence length of the data.
            in_channels: Number of input channels.
            image_width_pixels: The size of the image's x dimension.
            image_height_pixels: The size of the image's y dimension.
            out_features: Number of output features.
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
        cnn_output_shape = _output_shape_after_layers(
            (sequence_length, image_width_pixels, image_height_pixels),
            n_res_blocks,
            kernel_size=pool_size,
            padding=(0, 0, 0),
            stride=pool_size,
        )

        # Calculate the size of the output of the 3D convolutional layers
        cnn_output_size = hidden_channels * math.prod(cnn_output_shape)

        layers = [
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=hidden_channels,
                kernel_size=(3, 3, 3),
                padding=(1, 1, 1),
            ),
        ]

        for _ in range(n_res_blocks):
            layers += [
                ResidualConv3dBlock(
                    in_channels=hidden_channels,
                    n_layers=n_res_block_layers,
                    batch_norm=batch_norm,
                    dropout_frac=dropout_frac,
                ),
                nn.AvgPool3d(kernel_size=pool_size, stride=pool_size),
            ]

        layers += [
            nn.ELU(),
            nn.Flatten(start_dim=1, end_dim=-1),
            nn.Linear(in_features=cnn_output_size, out_features=out_features),
            nn.ELU(),
        ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""
        # Conv3d expects channels before time: batch_size, channels, sequence_length, x, y
        x = torch.swapaxes(x, 1, 2)
        return self.layers(x)
