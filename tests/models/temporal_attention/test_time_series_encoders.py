import pytest
import torch
import torch.nn.functional as F

from pvnet.models.temporal_attention.time_series_encoders import LinearPatchEncoder


@pytest.mark.parametrize(
    "sequence_length, patch_length, stride, expected_num_tokens",
    [
        # The patches fit exactly, so there is no padding
        (16, 4, 4, 4),
        (19, 1, 1, 19),
        # One step of padding makes 20 steps, which fit 5 patches
        (19, 4, 4, 5),
        # Two steps of padding make 21 steps, which fit 6 overlapping patches
        (19, 6, 3, 6),
    ],
)
def test_linear_patch_encoder_forward(sequence_length, patch_length, stride, expected_num_tokens):
    model = LinearPatchEncoder(
        sequence_length, in_channels=2, out_features=8, patch_length=patch_length, stride=stride
    )
    y = model(torch.randn(2, sequence_length, 2))
    assert model.num_tokens == expected_num_tokens
    assert tuple(y.shape) == (2, expected_num_tokens, 8), y.shape


def test_linear_patch_encoder_padding():
    """The padding is at the start, so the last patch ends at the last time step."""
    model = LinearPatchEncoder(5, in_channels=1, out_features=1, patch_length=2, stride=2)
    with torch.no_grad():
        model.patch_projection.weight.copy_(torch.tensor([[[1.0, 10.0]]]))
        model.patch_projection.bias.zero_()

    y = model(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]).reshape(1, 5, 1))

    # The patches are [0, 1], [2, 3] and [4, 5], where 0 is padding
    assert y.flatten().tolist() == [10.0, 32.0, 54.0]


def test_linear_patch_encoder_backward():
    model = LinearPatchEncoder(19, in_channels=2, out_features=8, patch_length=4, stride=4)
    y_hat = model(torch.randn(2, 19, 2))
    # Calculate a loss and backward to check gradients flow through the model
    loss = F.l1_loss(y_hat, torch.zeros_like(y_hat))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_linear_patch_encoder_rejects_short_sequence():
    """Construction fails when the sequence is shorter than one patch."""
    with pytest.raises(ValueError, match="must be at least patch_length"):
        LinearPatchEncoder(3, in_channels=1, out_features=8, patch_length=4, stride=1)
