"""Tests and fixtures for CPU-only Trainer and offline W&B logging."""

from pathlib import Path

import pytest
import torch
import wandb
from omegaconf import DictConfig

from pvnet.training.train import train as pvnet_train
from pvnet.utils import DATA_CONFIG_NAME, FULL_CONFIG_NAME, LOCATIONS_NAME, MODEL_CONFIG_NAME


@pytest.fixture()
def wandb_save_dir(session_tmp_path) -> str:
    """Return W&B save dir under session temp path."""
    save_dir = str(session_tmp_path / "wandb")
    return save_dir


@pytest.fixture()
def trainer_cfg_cpu() -> dict:
    """Tiny CPU-only Trainer config."""
    return {
        "_target_": "lightning.pytorch.Trainer",
        "max_epochs": 1,
        "limit_train_batches": 1,
        "limit_val_batches": 1,
        "accelerator": "cpu",
        "enable_checkpointing": True,
        "log_every_n_steps": 1,
        "enable_progress_bar": False,
    }


@pytest.fixture()
def logger_cfg(wandb_save_dir: str) -> dict:
    """W&B logger config."""
    return {
        "wandb": {
            "_target_": "lightning.pytorch.loggers.wandb.WandbLogger",
            "project": "pvnet-tests",
            "save_dir": wandb_save_dir,
            "offline": True,
            "name": "train-offline-integration",
            "log_model": False,
        }
    }


@pytest.fixture()
def ckpt_cfg(wandb_save_dir: str) -> dict:
    """ModelCheckpoint config."""
    ckpt_dir = str(Path(wandb_save_dir).parent / "ckpts")
    return {
        "ckpt": {
            "_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
            "dirpath": ckpt_dir,
            "save_top_k": 1,
            "monitor": "MAE/val",
            "mode": "min",
            "save_on_train_epoch_end": False,
        },
        "last_ckpt": {
            "_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
            "dirpath": ckpt_dir,
            "filename": "last",
            "enable_version_counter": False,
            "save_on_train_epoch_end": False,
        },
    }


def build_lit_late_fusion_cfg() -> dict:
    """Build config for PVNetLightningModule + minimal LateFusionModel."""
    return {
        "_target_": "pvnet.training.lightning_module.PVNetLightningModule",
        "model": {
            "_target_": "pvnet.models.LateFusionModel",
            "output_quantiles": [0.1, 0.5, 0.9],
            "sat_encoder": None,
            "nwp_encoders": None,
            "add_location_channel": False,
            "output_network": {
                "_target_": "pvnet.models.late_fusion.output_networks.ResidualLinearNetwork",
                "_partial_": True,
                "fc_hidden_features": 128,
                "n_res_blocks": 6,
                "n_res_block_layers": 2,
                "dropout_frac": 0.0,
            },
            "location_id_mapping": None,
            "location_embedding_dim": None,
            "generation_encoder": {
                "_target_": "pvnet.models.late_fusion.time_series_encoders.FlattenEncoder",
                "_partial_": True,
                "sequence_length": 3,
            },
            "output_sequence_length": 16,
        },
        "optimizer": {
            "_target_": "pvnet.optimizers.Adam",
            "lr": 1e-3,
        },
    }

def test_train_pvnet(
    data_config_path,
    trainer_cfg_cpu,
    logger_cfg,
    ckpt_cfg,
    wandb_save_dir
):
    """Train pvnet model with W&B offline."""
    cfg = DictConfig({
        "seed": 42,
        "datamodule": {
            "_target_": "pvnet.datamodule.PVNetDataModule",
            "train_periods": [[None, None]],
            "val_periods": [[None, None]],
            "configuration": str(data_config_path),
            "batch_size": 2,
            "num_workers": 0,
            "prefetch_factor": None,
        },
        "model": build_lit_late_fusion_cfg(),
        "logger": logger_cfg,
        "callbacks": ckpt_cfg,
        "trainer": trainer_cfg_cpu,
        "model_name": "test_model",
        "ckpt_path": None,
    })

    pvnet_train(cfg)

    # Check that checkpoint exists
    ckpt_paths = list(Path(wandb_save_dir).parent.glob("*/last.ckpt"))
    assert len(ckpt_paths) == 1,  f"expected one checkpoint called last.ckpt at end of epoch, got {ckpt_paths}"

    # Check that the configs and locations needed to publish the model are saved with it
    save_dir = ckpt_paths[0].parent
    for filename in [MODEL_CONFIG_NAME, DATA_CONFIG_NAME, LOCATIONS_NAME, FULL_CONFIG_NAME]:
        assert (save_dir / filename).is_file(), f"{filename} was not saved"

def _assert_same_dict(dict0: dict, dict1: dict, desc: str = ""):
    """
    Helper function to compare nested dictionaries containing torch tensors.
    """
    assert dict0.keys() == dict1.keys(), f"Key mismatch: {dict0.keys()}, {dict1.keys()}"
    for key, value in dict0.items():
        if isinstance(value, dict):
            _assert_same_dict(value, dict1[key], desc=f"{desc}.{key}")
        else:
            torch.testing.assert_close(dict1[key], value, atol=1e-9, rtol=0, 
                                       msg=f"Checkpoints different for key '{key}' in {desc}: {dict1[key]} vs {value}")

    
def test_checkpoint_load(
    data_config_path,
    trainer_cfg_cpu,
    logger_cfg,
    ckpt_cfg,
    wandb_save_dir
):
    """Test saving and loading from checkpoint from previous test"""
    ckpt_epoch0_path = next(iter(Path(wandb_save_dir).parent.glob("*/epoch=0*.ckpt")))

    # Extend max_epochs by 1 to continue training from checkpoint
    trainer_cfg_cpu['max_epochs'] = 2

    cfg = DictConfig({
            "seed": 42,
            "datamodule": {
                "_target_": "pvnet.datamodule.PVNetDataModule",
                "train_periods": [[None, None]],
                "val_periods": [[None, None]],
                "configuration": str(data_config_path),
                "batch_size": 2,
                "num_workers": 0,
                "prefetch_factor": None,
            },
            "model": build_lit_late_fusion_cfg(),
            "logger": logger_cfg,
            "callbacks": ckpt_cfg,
            "trainer": trainer_cfg_cpu,
            "model_name": "test_model",
            "ckpt_path": ckpt_epoch0_path,
        })

    # Repeat training twice to check that we get the same results from the same checkpoint
    for _ in range(2):
        # Make sure wandb is reset before running pvnet
        wandb.finish()
        pvnet_train(cfg)

    # Check there are now two files at end of epoch=1
    ckpt_epoch1_path = list(Path(wandb_save_dir).parent.glob("*/epoch=1*.ckpt"))
    assert len(ckpt_epoch1_path) == 2, f"expected 2 checkpoints at end of epoch 2, got {len(ckpt_epoch1_path)}, {ckpt_epoch1_path}"

    # Load both checkpoints and compare 
    ckpt0 = torch.load(ckpt_epoch1_path[0], map_location="cpu", weights_only=False)
    ckpt1 = torch.load(ckpt_epoch1_path[1], map_location="cpu", weights_only=False)

    # Compare state_dict
    _assert_same_dict(ckpt0['state_dict'], ckpt1['state_dict'], desc="state_dict")

    # Compare optimizer state which is stored at each step
    _assert_same_dict(ckpt0['optimizer_states'][-1], ckpt1['optimizer_states'][-1], desc="optimizer_states")


def build_lit_temporal_attention_cfg(raw_temporal_attention_model_kwargs: dict) -> dict:
    """Build config for PVNetLightningModule + TemporalAttentionModel."""
    return {
        "_target_": "pvnet.training.lightning_module.PVNetLightningModule",
        "model": {
            "_target_": "pvnet.models.TemporalAttentionModel",
            **raw_temporal_attention_model_kwargs,
        },
        "optimizer": {
            "_target_": "pvnet.optimizers.Adam",
            "lr": 1e-3,
        },
    }


def test_train_temporal_attention(
    tmp_path,
    data_config_path,
    raw_temporal_attention_model_kwargs,
    trainer_cfg_cpu,
    logger_cfg,
    ckpt_cfg,
):
    """Train temporal attention model with W&B offline."""
    # Save to this test's own directory, so the checkpoints of the tests above are not affected
    logger_cfg["wandb"]["save_dir"] = str(tmp_path / "wandb")
    for callback_cfg in ckpt_cfg.values():
        callback_cfg["dirpath"] = str(tmp_path / "ckpts")

    cfg = DictConfig({
        "seed": 42,
        "datamodule": {
            "_target_": "pvnet.datamodule.PVNetDataModule",
            "train_periods": [[None, None]],
            "val_periods": [[None, None]],
            "configuration": str(data_config_path),
            "batch_size": 2,
            "num_workers": 0,
            "prefetch_factor": None,
        },
        "model": build_lit_temporal_attention_cfg(raw_temporal_attention_model_kwargs),
        "logger": logger_cfg,
        "callbacks": ckpt_cfg,
        "trainer": trainer_cfg_cpu,
        "model_name": "test_model",
        "ckpt_path": None,
    })

    # Make sure wandb is reset before running pvnet
    wandb.finish()
    pvnet_train(cfg)

    # Check that checkpoint exists
    ckpt_paths = list(tmp_path.glob("*/last.ckpt"))
    assert len(ckpt_paths) == 1, f"expected one last.ckpt at end of epoch, got {ckpt_paths}"

    # Check that the configs and locations needed to publish the model are saved with it
    save_dir = ckpt_paths[0].parent
    for filename in [MODEL_CONFIG_NAME, DATA_CONFIG_NAME, LOCATIONS_NAME, FULL_CONFIG_NAME]:
        assert (save_dir / filename).is_file(), f"{filename} was not saved"
    
