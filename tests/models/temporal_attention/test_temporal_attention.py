import torch
import torch.nn.functional as F


def test_model_forward(temporal_attention_model, batch):
    y = temporal_attention_model(batch)

    # Check output is the correct shape: [batch size=2, output_sequence_length=16, num_quantiles=3]
    assert tuple(y.shape) == (2, 16, 3), y.shape


def test_model_forward_generation_history(temporal_attention_model_generation_history, batch):

    y = temporal_attention_model_generation_history(batch)

    # Check output is the correct shape: [batch size=2, output_sequence_length=16, num_quantiles=3]
    assert tuple(y.shape) == (2, 16, 3), y.shape


def test_model_backward(temporal_attention_model, batch):
    y_hat = temporal_attention_model(batch)
    # Calculate a loss and backward to check gradients flow through the model
    loss = F.l1_loss(y_hat, torch.zeros_like(y_hat))
    loss.backward()
    assert all(p.grad is not None for p in temporal_attention_model.parameters())
