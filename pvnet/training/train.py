"""Training"""
import logging
import os
import shutil

import hydra
from lightning.pytorch import (
    Callback,
    LightningDataModule,
    LightningModule,
    Trainer,
    seed_everything,
)
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import Logger, WandbLogger
from ocf_data_sampler.config import load_yaml_configuration
from omegaconf import DictConfig, OmegaConf

from pvnet.utils import (
    DATA_CONFIG_NAME,
    FULL_CONFIG_NAME,
    LOCATIONS_NAME,
    MODEL_CONFIG_NAME,
)

logger = logging.getLogger(__name__)


def train(config: DictConfig) -> None:
    """Contains training pipeline.

    Instantiates all PyTorch Lightning objects from config.

    Args:
        config: Configuration composed by Hydra.
    """

    # Set seed for random number generators in pytorch, numpy and python.random
    if "seed" in config:
        seed_everything(config.seed, workers=True)

    # Init lightning datamodule
    datamodule: LightningDataModule = hydra.utils.instantiate(config.datamodule)

    # Init lightning model
    model: LightningModule = hydra.utils.instantiate(config.model)

    # Init lightning loggers
    loggers: list[Logger] = []
    if "logger" in config:
        for lg_conf in config.logger.values():
            loggers.append(hydra.utils.instantiate(lg_conf))

    # Init lightning callbacks
    callbacks: list[Callback] = []
    if "callbacks" in config:
        for cb_conf in config.callbacks.values():
            callbacks.append(hydra.utils.instantiate(cb_conf))

    # Align the wandb id with the checkpoint path
    # - only works if wandb logger and model checkpoint used
    # - this makes it easy to push the model to huggingface
    use_wandb_logger = False
    for logger in loggers:
        if isinstance(logger, WandbLogger):
            use_wandb_logger = True
            wandb_logger = logger
            break

    # Set the output directory based in the wandb-id of the run
    if use_wandb_logger:
        ckpt_callbacks = [cb for cb in callbacks if isinstance(cb, ModelCheckpoint)]
        if ckpt_callbacks:
            wandb_id = wandb_logger.experiment.id

            # Save run results to the expected folder but with folder name set by ID
            save_dir = "/".join(ckpt_callbacks[0].dirpath.split("/")[:-1] + [wandb_id])

            # Point every ckpt callback (best + last) at same folder
            for cb in ckpt_callbacks:
                cb.dirpath = save_dir

            # Save model config
            os.makedirs(save_dir, exist_ok=True)
            OmegaConf.save(config.model, f"{save_dir}/{MODEL_CONFIG_NAME}")

            # Save data config to output directory and to wandb
            data_config = config.datamodule.configuration
            shutil.copyfile(data_config, f"{save_dir}/{DATA_CONFIG_NAME}")
            wandb_logger.experiment.save(f"{save_dir}/{DATA_CONFIG_NAME}", base_path=save_dir)

            # Save locations CSV to output directory and to wandb
            locations_csv = load_yaml_configuration(data_config).sampling_grid.locations_csv_path
            shutil.copyfile(locations_csv, f"{save_dir}/{LOCATIONS_NAME}")
            wandb_logger.experiment.save(f"{save_dir}/{LOCATIONS_NAME}", base_path=save_dir)

            # Save full hydra config to output directory and to wandb
            OmegaConf.save(config, f"{save_dir}/{FULL_CONFIG_NAME}")
            wandb_logger.experiment.save(f"{save_dir}/{FULL_CONFIG_NAME}", base_path=save_dir)

    trainer: Trainer = hydra.utils.instantiate(
        config.trainer,
        logger=loggers,
        _convert_="partial",
        callbacks=callbacks,
    )

    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=config.ckpt_path if 'ckpt_path' in config else None
    )
