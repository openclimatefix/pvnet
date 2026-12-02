"""Model which uses mutliple prediction heads"""
import torch
from ocf_data_sampler.datasets import TensorBatch
from torch import nn

from pvnet.models.base_model import BaseModel


class Ensemble(BaseModel):
    """Ensemble of PVNet models"""

    def __init__(
        self,
        model_list: list[BaseModel],
        weights: list[float] | None = None,
    ):
        """Ensemble of PVNet models

        Args:
            model_list: A list of PVNet models to ensemble
            weights: A list of weighting to apply to each model. If None, the models are weighted
                equally.
        """

        # Surface check all the models are compatible
        output_quantiles = []
        output_sequence_length = []

        # Get some model properties from each model
        for model in model_list:
            output_quantiles.append(model.output_quantiles)
            output_sequence_length.append(model.output_sequence_length)

        # Check these properties are all the same
        for param_list in [
            output_quantiles,
            output_sequence_length,
        ]:
            assert all(p == param_list[0] for p in param_list), param_list

        super().__init__(
            output_sequence_length=output_sequence_length[0],
            output_quantiles=output_quantiles[0],
        )

        self.model_list = nn.ModuleList(model_list)

        if weights is None:
            weights = torch.ones(len(model_list)) / len(model_list)
        else:
            assert len(weights) == len(model_list)
            weights = torch.Tensor(weights) / sum(weights)
        self.weights = nn.Parameter(weights, requires_grad=False)

    def forward(self, x: TensorBatch) -> torch.Tensor:
        """Run the model forward"""
        y_hat = 0
        for weight, model in zip(self.weights, self.model_list):
            y_hat = model(x) * weight + y_hat
        return y_hat
