import pytest
import torch
import torch.nn.functional as F

from pvnet.models.late_fusion.spatiotemporal_encoders import Conv3dEncoder, ResidualConv3dEncoder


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
@pytest.mark.parametrize(
    "conv_kwargs",
    [
        {},
        {"stride": 2, "padding": 1},
        {"stride": [2, 1, 1]},
    ],
)
def test_conv3d_encoder_forward(satellite_batch_component, encoder_model_kwargs, conv_kwargs):
    _test_model_forward(
        satellite_batch_component, Conv3dEncoder, encoder_model_kwargs | conv_kwargs
    )


def test_residual_conv3d_encoder_forward(satellite_batch_component, encoder_model_kwargs):
    _test_model_forward(satellite_batch_component, ResidualConv3dEncoder, encoder_model_kwargs)


@pytest.mark.parametrize("model_class", [Conv3dEncoder, ResidualConv3dEncoder])
def test_encoder_forward_non_square(encoder_model_kwargs, model_class):
    """Encoders accept images with different widths and heights."""
    model_kwargs = encoder_model_kwargs | {"image_width_pixels": 24, "image_height_pixels": 16}
    # Input is (batch, time, channel, x, y)
    batch = torch.randn(2, 7, 11, 24, 16)
    _test_model_forward(batch, model_class, model_kwargs)


# Test model backward on all models
def test_conv3d_encoder_backward(satellite_batch_component, encoder_model_kwargs):
    _test_model_backward(satellite_batch_component, Conv3dEncoder, encoder_model_kwargs)


def test_residual_conv3d_encoder_backward(satellite_batch_component, encoder_model_kwargs):
    _test_model_backward(satellite_batch_component, ResidualConv3dEncoder, encoder_model_kwargs)


@pytest.mark.parametrize(
    "model_class, too_small_kwargs",
    [
        # Without time padding, each kernel-3 layer shortens the 2-step sequence by 2
        (Conv3dEncoder, {"sequence_length": 2, "padding": 0}),
        # Each block halves the 24-pixel image: 12, 6, 3, 1, then 0
        (ResidualConv3dEncoder, {"n_res_blocks": 5}),
    ],
)
def test_encoder_rejects_empty_output(encoder_model_kwargs, model_class, too_small_kwargs):
    """Construction fails when a layer would produce an empty dimension."""
    with pytest.raises(ValueError, match="is too small for"):
        model_class(**encoder_model_kwargs | too_small_kwargs)
