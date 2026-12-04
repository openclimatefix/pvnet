"""Training"""
import logging
import os
import shutil

import hydra
import torch
from lightning.pytorch import (
    Callback,
    LightningDataModule,
    LightningModule,
    Trainer,
    seed_everything,
)
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import Logger, WandbLogger
from omegaconf import DictConfig, OmegaConf

from pvnet.utils import (
    DATA_CONFIG_NAME,
    FULL_CONFIG_NAME,
    MODEL_CONFIG_NAME,
)

log = logging.getLogger(__name__)


def resolve_monitor_loss(output_quantiles: list | None) -> str:
    """Return the desired metric to monitor based on whether quantile regression is being used.

    The adds the option to use something like:
        monitor: "${resolve_monitor_loss:${model.model.output_quantiles}}"

    in early stopping and model checkpoint callbacks so the callbacks config does not need to be
    modified depending on whether quantile regression is being used or not.
    """
    if output_quantiles is None:
        return "MAE/val"
    else:
        return "quantile_loss/val"


OmegaConf.register_new_resolver("resolve_monitor_loss", resolve_monitor_loss)


def save_best_model_as_safetensors(
    config: DictConfig,
    model: LightningModule,
    ckpt_callbacks: list[ModelCheckpoint],
    save_dir: str,
    wandb_logger: WandbLogger,
) -> None:
    """Export the best checkpoint in the same format as `scripts/checkpoint_to_huggingface.py`.

    Writes the safetensors weights, model config, minimised data config, full experiment config
    and a model card to `{save_dir}/hf`.
    """
    # Use the best checkpoint from the monitored callback
    best_paths = [cb.best_model_path for cb in ckpt_callbacks if cb.monitor and cb.best_model_path]
    if not best_paths:
        log.warning("No best checkpoint found - skipping safetensors export")
        return
    ckpt_path = best_paths[0]

    log.info(f"Exporting {ckpt_path} to safetensors")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict=checkpoint["state_dict"])

    model_config = OmegaConf.to_container(config.model, resolve=True)["model"]
    experiment = wandb_logger.experiment
    output_dir = f"{save_dir}/hf"

    model.model.save_pretrained(
        save_directory=output_dir,
        model_config=model_config,
        data_config_path=f"{save_dir}/{DATA_CONFIG_NAME}",
        experiment_config_path=f"{save_dir}/{FULL_CONFIG_NAME}",
        wandb_repo=f"{experiment.entity}/{experiment.project}",
        wandb_ids=experiment.id,
        card_template_path=config.get("card_template_path", None),
        push_to_hub=False,
    )
    log.info(f"Saved safetensors model to {output_dir}")


def train(config: DictConfig) -> None:
    """Contains training pipeline.

    Instantiates all PyTorch Lightning objects from config.

    Args:
        config (DictConfig): Configuration composed by Hydra.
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
    ckpt_callbacks: list[ModelCheckpoint] = []
    save_dir = None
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

            # Save full hydra config to output directory and to wandb
            OmegaConf.save(config, f"{save_dir}/{FULL_CONFIG_NAME}")
            wandb_logger.experiment.save(f"{save_dir}/{FULL_CONFIG_NAME}", base_path=save_dir)

    trainer: Trainer = hydra.utils.instantiate(
        config.trainer,
        logger=loggers,
        _convert_="partial",
        callbacks=callbacks,
    )

    # Train the model completely
    trainer.fit(model=model, datamodule=datamodule, 
                ckpt_path=config.ckpt_path if 'ckpt_path' in config else None)

    # Optionally export the best checkpoint to safetensors format alongside the .ckpt files
    if config.get("save_safetensors", False) and trainer.is_global_zero:
        if save_dir is None:
            log.warning(
                "save_safetensors requires the wandb logger and a ModelCheckpoint callback - "
                "skipping export"
            )
        else:
            try:
                save_best_model_as_safetensors(
                    config, model, ckpt_callbacks, save_dir, wandb_logger
                )
            except Exception:
                log.exception(
                    "Failed to export safetensors model. The .ckpt files are still saved and can "
                    "be converted with scripts/checkpoint_to_huggingface.py"
                )
