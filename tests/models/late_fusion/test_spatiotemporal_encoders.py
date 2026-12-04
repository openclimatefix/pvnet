from pvnet.models.late_fusion.spatiotemporal_encoders import Conv3dEncoder, ResidualConv3dEncoder


def _test_model_forward(batch, model_class, model_kwargs):
    model = model_class(**model_kwargs)
    y = model(batch)
    assert tuple(y.shape) == (2, model_kwargs["out_features"]), y.shape


def _test_model_backward(batch, model_class, model_kwargs):
    model = model_class(**model_kwargs)
    y = model(batch)
    # Backwards on sum drives sum to zero
    y.sum().backward()


# Test model forward on all models
def test_conv3d_encoder_forward(satellite_batch_component, encoder_model_kwargs):
    _test_model_forward(satellite_batch_component, Conv3dEncoder, encoder_model_kwargs)


def test_residual_conv3d_encoder_forward(satellite_batch_component, encoder_model_kwargs):
    _test_model_forward(satellite_batch_component, ResidualConv3dEncoder, encoder_model_kwargs)


# Test model backward on all models
def test_conv3d_encoder_backward(satellite_batch_component, encoder_model_kwargs):
    _test_model_backward(satellite_batch_component, Conv3dEncoder, encoder_model_kwargs)


def test_residual_conv3d_encoder_backward(satellite_batch_component, encoder_model_kwargs):
    _test_model_backward(satellite_batch_component, ResidualConv3dEncoder, encoder_model_kwargs)
