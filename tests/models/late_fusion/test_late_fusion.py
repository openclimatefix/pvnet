def test_model_forward(late_fusion_model, batch):
    y = late_fusion_model(batch)

    # Check output is the correct shape: [batch size=2, output_sequence_length=16, num_quantiles=3]
    assert tuple(y.shape) == (2, 16, 3), y.shape

def test_model_forward_generation_history(late_fusion_model_generation_history, batch):

    y = late_fusion_model_generation_history(batch)

    # Check output is the correct shape: [batch size=2, output_sequence_length=16, num_quantiles=3]
    assert tuple(y.shape) == (2, 16, 3), y.shape


def test_model_backward(late_fusion_model, batch):
    y = late_fusion_model(batch)

    # Backwards on sum drives sum to zero
    y.sum().backward()
