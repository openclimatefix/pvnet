"""Tests for model and trainer configuration validation utilities."""

import re

import pytest
import torch

from pvnet.training.utils import validate_batch_for_model, validate_gpu_config


@pytest.mark.parametrize("model_fixture", ["late_fusion_model", "temporal_attention_model"])
def test_validate_batch_for_model(batch, model_fixture, request):
    """Test batch validation utility function."""
    # This should pass as full uk_batch is valid
    validate_batch_for_model(batch=batch, model=request.getfixturevalue(model_fixture))


def test_validate_batch_for_model_raises_error(late_fusion_model):
    """Test that the validation raises an error for a mismatched batch."""
    # Create batch that is missing required NWP data
    minimal_batch = {"generation_target": torch.randn(2, 16)}
    with pytest.raises(ValueError, match="Model uses NWP data but 'nwp' missing from batch."):
        validate_batch_for_model(batch=minimal_batch, model=late_fusion_model)


def test_validate_batch_for_model_raises_for_nwp_image_size(batch, late_fusion_model):
    """Test that an NWP image size mismatch is caught and reported with the full shape."""
    source, nwp_tensor = next(iter(batch["nwp"].items()))
    _, seq, ch, x, y = nwp_tensor.shape
    # Drop the last y row so only the image height is wrong
    cropped_batch = {**batch, "nwp": {**batch["nwp"], source: nwp_tensor[..., :-1]}}

    expected_message = (
        f"batch['nwp']['{source}'] shape mismatch: expected (time, channel, x, y) = "
        f"{(seq, ch, x, y)}, got {(seq, ch, x, y - 1)}"
    )
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        validate_batch_for_model(batch=cropped_batch, model=late_fusion_model)


@pytest.mark.parametrize(
    "trainer",
    [
        {"devices": "auto"},
        {"devices": 2},
        {"devices": [0, 1]},
    ],
    ids=["devices=auto", "devices=2", "devices=[0,1]"],
)

def test_validate_gpu_config_rejects_multi_gpu_configs_when_multiple_gpus_available(
    trainer_cfg,
    trainer,
    monkeypatch,
):
    """Reject configs that may use multiple GPUs when multiple GPUs are available."""
    monkeypatch.setattr("pvnet.training.utils.torch.cuda.device_count", lambda: 2)

    with pytest.raises(ValueError, match="does not support multi-GPU training"):
        validate_gpu_config(trainer_cfg(trainer))

@pytest.mark.parametrize(
    "trainer",
    [
        {"devices": "auto"},
        {"devices": 2},
        {"devices": [0, 1]},
    ],
    ids=["devices=auto", "devices=2", "devices=[0,1]"],
)

def test_validate_gpu_config_allows_configs_when_only_one_gpu_available(
    trainer_cfg,
    trainer,
    monkeypatch,
):
    """Do not raise if multi-GPU training is impossible on the current machine."""
    monkeypatch.setattr("pvnet.training.utils.torch.cuda.device_count", lambda: 1)

    validate_gpu_config(trainer_cfg(trainer))

@pytest.mark.parametrize(
    "trainer",
    [
        {"devices": 1},
        {"devices": [0]},
        {"accelerator": "cpu", "devices": "auto"},
    ],
    ids=["devices=1", "devices=[0]", "cpu-auto"],
)

def test_validate_gpu_config_allows_single_device_configs(
    trainer_cfg,
    trainer,
    monkeypatch,
):
    """Allow configs that cannot use multiple CUDA GPUs."""
    monkeypatch.setattr("pvnet.training.utils.torch.cuda.device_count", lambda: 2)

    validate_gpu_config(trainer_cfg(trainer))


def test_validate_batch_longer_sequence(batch, late_fusion_model):
    """Test validation raises error when solar longer than required"""

    enc = late_fusion_model.sat_encoder
    actual_ch = enc.in_channels - int(late_fusion_model.add_location_channel)
    exp_len = late_fusion_model.solar_encoder.sequence_length

    longer_batch = {
        "satellite": torch.randn(
            1,
            enc.sequence_length,
            actual_ch,
            enc.image_width_pixels,
            enc.image_height_pixels,
        ),
        "nwp": batch["nwp"],
        "generation_input": batch["generation_input"],
        "generation_target": batch["generation_target"],
        "solar_azimuth": torch.randn(1, exp_len + 1),
        "solar_elevation": torch.randn(1, exp_len + 1),
    }

    with pytest.raises(ValueError, match=r"batch\['solar_azimuth'\] shape mismatch"):
        validate_batch_for_model(batch=longer_batch, model=late_fusion_model)


def test_validate_batch_against_shorter_sequence(late_fusion_model):
    """Test validation raises error when sequence shorter than required"""

    # Configured for sat only as of the moment
    late_fusion_model.nwp_encoders = None
    enc = late_fusion_model.sat_encoder
    actual_ch = enc.in_channels - int(late_fusion_model.add_location_channel)
    
    short_batch = {
        "satellite": torch.randn(
            1, 
            1,
            actual_ch, 
            enc.image_width_pixels,
            enc.image_height_pixels
        ),
    }
    
    with pytest.raises(ValueError, match=r"batch\['satellite'\] shape mismatch"):
        validate_batch_for_model(batch=short_batch, model=late_fusion_model)
