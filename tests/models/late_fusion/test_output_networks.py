import pytest
import torch
import torch.nn.functional as F

from pvnet.models.late_fusion.output_networks import ResidualLinearNetwork


@pytest.fixture()
def simple_linear_batch():
    return torch.rand(2, 100)


@pytest.fixture()
def fc_batch_batch():
    return torch.rand(2, 100)


@pytest.fixture()
def linear_network_kwargs():
    return {"in_features": 100, "out_features": 10}


def _test_model_forward(batch, model_class, model_kwargs):
    model = model_class(**model_kwargs)
    y = model(batch)
    assert tuple(y.shape) == (2, model_kwargs["out_features"]), y.shape


def _test_model_backward(batch, model_class, model_kwargs):
    model = model_class(**model_kwargs)
    y_hat = model(batch)
    # Calculate a loss and backward to check gradients flow through the model
    loss = F.l1_loss(y_hat, torch.zeros_like(y_hat))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


# Test model forward on all models
def test_residual_linear_network_forward(simple_linear_batch, linear_network_kwargs):
    _test_model_forward(simple_linear_batch, ResidualLinearNetwork, linear_network_kwargs)


def test_residual_linear_network_backward(simple_linear_batch, linear_network_kwargs):
    _test_model_backward(simple_linear_batch, ResidualLinearNetwork, linear_network_kwargs)
