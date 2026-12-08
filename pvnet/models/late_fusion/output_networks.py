"""Networks to combine 1D feature vectors from different sources and make final predictions"""

from abc import ABCMeta, abstractmethod

import torch
from torch import nn


class OutputNetwork(nn.Module, metaclass=ABCMeta):
    """Abstract class for a network to combine the features from all the inputs."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
    ):
        """Abstract class for a network to combine the features from all the inputs.

        Args:
            in_features: Number of input features.
            out_features: Number of output features.
        """
        super().__init__()

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""


class ResidualLinearBlock(nn.Module):
    """Residual block of 'full pre-activation' similar to the block in figure 4(e) of [1].

    This was the best performing residual block tested in the study. This implementation differs
    from that block just by using LeakyReLU activation to avoid dead neuron, and by including
    optional dropout in the residual branch. This is also a 1D fully connected layer residual block
    rather than a 2D convolutional block.

    Sources:
        [1] https://arxiv.org/pdf/1603.05027.pdf
    """

    def __init__(
        self,
        in_features: int,
        *,
        n_layers: int,
        batch_norm: bool,
        dropout_frac: float,
    ):
        """Residual block of 'full pre-activation' similar to the block in figure 4(e) of [1].

        Sources:
            [1] https://arxiv.org/pdf/1603.05027.pdf

        Args:
            in_features: Number of input features.
            n_layers: Number of layers in residual pathway.
            batch_norm: Whether to use batchnorm
            dropout_frac: Probability of an element to be zeroed.
        """
        super().__init__()

        layers = []
        for _ in range(n_layers):
            if batch_norm:
                layers.append(nn.BatchNorm1d(in_features))
            if dropout_frac > 0:
                layers.append(nn.Dropout(p=dropout_frac))
            layers += [
                nn.LeakyReLU(),
                nn.Linear(
                    in_features=in_features,
                    out_features=in_features,
                ),
            ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""
        return self.layers(x) + x


class ResidualLinearNetwork(OutputNetwork):
    """Fully connected deep network based on ResNet architecture.

    It uses LeakyReLU activations internally, and optional batchnorm in the residual branches. The
    residual blocks are implemented based on the best performing block in [1].

    Sources:
        [1] https://arxiv.org/pdf/1603.05027.pdf
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        fc_hidden_features: int = 128,
        n_res_blocks: int = 4,
        n_res_block_layers: int = 2,
        batch_norm: bool = True,
        dropout_frac: float = 0.0,
    ):
        """Fully connected deep network based on ResNet architecture.

        Args:
            in_features: Number of input features.
            out_features: Number of output features.
            fc_hidden_features: Number of features in middle hidden layers.
            n_res_blocks: Number of residual blocks to use.
            n_res_block_layers: Number of fully-connected layers used in each residual block.
            batch_norm: Whether to include batch normalisation.
            dropout_frac: Probability of an element to be zeroed in the residual pathways.
        """
        super().__init__(in_features, out_features)

        layers = [nn.Linear(in_features=in_features, out_features=fc_hidden_features)]

        for _ in range(n_res_blocks):
            layers.append(
                ResidualLinearBlock(
                    in_features=fc_hidden_features,
                    n_layers=n_res_block_layers,
                    batch_norm=batch_norm,
                    dropout_frac=dropout_frac,
                )
            )

        layers += [
            nn.LeakyReLU(),
            nn.Linear(in_features=fc_hidden_features, out_features=out_features),
            nn.LeakyReLU(negative_slope=0.01),
        ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run model forward"""
        return self.layers(x)
