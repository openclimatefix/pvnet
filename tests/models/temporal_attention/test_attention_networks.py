from functools import partial

import pytest
import torch
import torch.nn.functional as F

from pvnet.models.late_fusion.output_networks import ResidualLinearNetwork
from pvnet.models.temporal_attention.attention_networks import PositionalCrossAttentionNetwork

num_tokens_per_source = {"satellite": 7, "generation": 2}


def _make_network(t0_embedding_features: int | None) -> PositionalCrossAttentionNetwork:
    return PositionalCrossAttentionNetwork(
        output_sequence_length=16,
        num_tokens_per_source=num_tokens_per_source,
        in_features=8,
        t0_embedding_features=t0_embedding_features,
        n_heads=2,
        dropout_frac=0.0,
        key_query_network=partial(ResidualLinearNetwork, fc_hidden_features=16, n_res_blocks=1),
    )


def _make_tokens() -> dict[str, torch.Tensor]:
    return {k: torch.randn(2, n, 8) for k, n in num_tokens_per_source.items()}


@pytest.mark.parametrize("t0_embedding_features", [None, 3])
def test_positional_cross_attention_network_forward(t0_embedding_features):
    model = _make_network(t0_embedding_features)
    t0_embedding = None if t0_embedding_features is None else torch.rand(2, t0_embedding_features)
    y = model(_make_tokens(), t0_embedding)
    assert tuple(y.shape) == (2, 16, 8), y.shape


def test_positional_cross_attention_network_backward():
    model = _make_network(3)
    y_hat = model(_make_tokens(), torch.rand(2, 3))
    # Calculate a loss and backward to check gradients flow through the model
    loss = F.l1_loss(y_hat, torch.zeros_like(y_hat))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_positional_cross_attention_weights_do_not_depend_on_tokens():
    """The attention weights do not depend on the tokens, so the output is affine in them."""
    model = _make_network(3).eval()
    t0_embedding = torch.rand(2, 3)
    tokens_a, tokens_b = _make_tokens(), _make_tokens()
    tokens_mean = {k: (tokens_a[k] + tokens_b[k]) / 2 for k in tokens_a}

    y_a = model(tokens_a, t0_embedding)
    y_b = model(tokens_b, t0_embedding)
    y_mean = model(tokens_mean, t0_embedding)

    torch.testing.assert_close(y_mean, (y_a + y_b) / 2)
