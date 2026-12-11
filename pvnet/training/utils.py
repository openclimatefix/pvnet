"""Utilities for training"""

import logging
from typing import TYPE_CHECKING

import rich.syntax
import rich.tree
import torch
from lightning.pytorch.utilities import rank_zero_only
from omegaconf import DictConfig, ListConfig, OmegaConf

if TYPE_CHECKING:
    from pvnet.models.base_model import BaseModel
    from pvnet.models.late_fusion.spatiotemporal_encoders import SpatiotemporalEncoder

logger = logging.getLogger(__name__)


def run_config_utilities(config: DictConfig) -> None:
    """A couple of optional utilities.

    Controlled by main config file:
    - forcing debug friendly configuration

    Modifies DictConfig in place.

    Args:
        config (DictConfig): Configuration composed by Hydra.
    """

    # Enable adding new keys to config
    OmegaConf.set_struct(config, False)

    # Force debugger friendly configuration if <config.trainer.fast_dev_run=True>
    if config.trainer.get("fast_dev_run"):
        logger.info("Forcing debugger friendly configuration! <config.trainer.fast_dev_run=True>")
        # Debuggers don't like GPUs or multiprocessing
        if config.trainer.get("gpus"):
            config.trainer.gpus = 0
        if config.datamodule.get("pin_memory"):
            config.datamodule.pin_memory = False
        if config.datamodule.get("num_workers"):
            config.datamodule.num_workers = 0
        if config.datamodule.get("prefetch_factor"):
            config.datamodule.prefetch_factor = None

    # Disable adding new keys to config
    OmegaConf.set_struct(config, True)


@rank_zero_only
def print_config(
    config: DictConfig,
    fields: tuple[str] = (
        "trainer",
        "model",
        "datamodule",
        "callbacks",
        "logger",
        "seed",
    ),
    resolve: bool = True,
) -> None:
    """Prints content of DictConfig using Rich library and its tree structure.

    Args:
        config (DictConfig): Configuration composed by Hydra.
        fields (Sequence[str], optional): Determines which main fields from config will
        be printed and in what order.
        resolve (bool, optional): Whether to resolve reference fields of DictConfig.
    """

    style = "dim"
    tree = rich.tree.Tree("CONFIG", style=style, guide_style=style)

    for field in fields:
        branch = tree.add(field, style=style, guide_style=style)

        config_section = config.get(field)

        branch_content = str(config_section)
        if isinstance(config_section, DictConfig):
            branch_content = OmegaConf.to_yaml(config_section, resolve=resolve)

        branch.add(rich.syntax.Syntax(branch_content, "yaml"))

    rich.print(tree)


def _check_spatiotemporal_input(
    name: str,
    tensor: torch.Tensor,
    enc: "SpatiotemporalEncoder",
    add_location_channel: bool,
) -> None:
    """Check a (batch, time, channel, x, y) input matches its spatiotemporal encoder."""
    expected = (
        enc.sequence_length,
        enc.in_channels - int(add_location_channel),
        enc.image_width_pixels,
        enc.image_height_pixels,
    )
    actual = tuple(tensor.shape[1:])
    if actual != expected:
        raise ValueError(
            f"{name} shape mismatch: expected (time, channel, x, y) = {expected}, got {actual}"
        )


def _check_input_shape(batch: dict, key: str, expected: tuple[int, ...]) -> None:
    """Check `batch[key]` exists and its shape after the batch dimension is `expected`."""
    if key not in batch:
        raise ValueError(f"Model uses '{key}' but it is missing from batch.")
    actual = tuple(batch[key].shape[1:])
    if actual != expected:
        raise ValueError(f"batch['{key}'] shape mismatch: expected {expected}, got {actual}")


def validate_batch_for_model(
    batch: dict,
    model: "BaseModel",
) -> None:
    """Check the batch has every input the model uses, with shapes the model expects."""
    logger.info("Performing batch shape validation against model config...")

    if model.nwp_encoders is not None:
        if "nwp" not in batch:
            raise ValueError("Model uses NWP data but 'nwp' missing from batch.")

        for source, enc in model.nwp_encoders.items():
            if source not in batch["nwp"]:
                raise ValueError(f"NWP source '{source}' missing from batch['nwp'].")

            _check_spatiotemporal_input(
                f"batch['nwp']['{source}']",
                batch["nwp"][source],
                enc,
                model.add_location_channel,
            )

    if model.sat_encoder is not None:
        if "satellite" not in batch:
            raise ValueError("Model uses sat data but 'satellite' missing from batch.")

        _check_spatiotemporal_input(
            "batch['satellite']",
            batch["satellite"],
            model.sat_encoder,
            model.add_location_channel,
        )

    for enc, keys in (
        (model.generation_encoder, ("generation_input",)),
        (model.solar_encoder, ("solar_azimuth", "solar_elevation")),
        (model.datetime_encoder, ("date_sin", "date_cos", "time_sin", "time_cos")),
    ):
        if enc is None:
            continue

        for key in keys:
            _check_input_shape(batch, key, (enc.sequence_length,))

    if model.t0_embedding_features is not None:
        _check_input_shape(batch, "t0_embedding", (model.t0_embedding_features,))

    # The target is absent at inference time
    if "generation_target" in batch:
        _check_input_shape(batch, "generation_target", (model.output_sequence_length,))

    logger.info("Batch shape validation successful.")


def validate_gpu_config(config: DictConfig) -> None:
    """Abort if the config may use multiple GPUs.

    PVNet does not currently support parallel training. This validation only
    raises when multiple CUDA GPUs are actually available and the trainer config
    could select more than one of them.
    """
    trainer_config = config.get("trainer", {})
    devices = trainer_config.get("devices")
    accelerator = str(trainer_config.get("accelerator", "auto")).lower()

    num_available_gpus = torch.cuda.device_count()

    if num_available_gpus <= 1:
        return

    if accelerator in {"cpu", "mps", "tpu"}:
        return

    if devices == "auto":
        msg = (
            f"`devices: 'auto'` may use all {num_available_gpus} available GPUs. "
            "PVNet does not support multi-GPU training. "
            "Use a single explicit device, for example `devices: [0]`."
        )
    elif isinstance(devices, int) and devices > 1:
        msg = (
            f"Detected `devices: {devices}` with {num_available_gpus} GPUs available. "
            "This requests multiple GPUs. PVNet does not support multi-GPU training. "
            "If you meant to select a specific GPU, for example GPU 2, use `devices: [2]`."
        )
    elif isinstance(devices, (list, tuple, ListConfig)) and len(devices) > 1:
        msg = (
            f"Detected `devices: {list(devices)}` with {num_available_gpus} GPUs available. "
            "This requests multiple GPUs. PVNet does not support multi-GPU training. "
            "Use a single explicit device, for example `devices: [0]`."
        )
    else:
        return

    raise ValueError(msg)
