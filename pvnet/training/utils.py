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


def validate_batch_against_config(
    batch: dict,
    model: "BaseModel",
) -> None:
    """Validates tensor shapes in batch against model configuration."""
    logger.info("Performing batch shape validation against model config...")

    # NWP validation
    if model.nwp_encoders is not None:
        if (nwp_dict := batch.get("nwp")) is None:
            raise ValueError("Model uses NWP data but 'nwp' missing from batch.")

        for source, enc in model.nwp_encoders.items():
            if (nwp_tensor := nwp_dict.get(source)) is None:
                raise ValueError(f"NWP source '{source}' missing from batch['nwp'].")

            exp_ch = enc.in_channels - int(model.add_location_channel)
            _, actual_seq, actual_ch, h, w = nwp_tensor.shape

            if (actual_seq != enc.sequence_length or actual_ch != exp_ch or 
                h != enc.image_size_pixels or w != enc.image_size_pixels):
                msg = (
                    f"NWP.{source} mismatch: Exp {enc.sequence_length}seq, {exp_ch}ch. "
                    f"Got {actual_seq}seq, {actual_ch}ch"
                )
                raise ValueError(msg)

    # Satellite validation
    if model.sat_encoder is not None:
        if (sat_data := batch.get("satellite")) is None:
            raise ValueError("Model uses sat data but 'satellite' missing from batch.")

        enc = model.sat_encoder
        exp_ch = enc.in_channels - int(model.add_location_channel)
        _, actual_seq, actual_ch, h, w = sat_data.shape

        if actual_ch != exp_ch or h != enc.image_size_pixels or w != enc.image_size_pixels:
            msg = (
                f"Sat mismatch: Exp {exp_ch}ch, {enc.image_size_pixels}px. "
                f"Got {actual_ch}ch, {h}x{w}px"
            )
            raise ValueError(msg)

        if actual_seq != enc.sequence_length:
            raise ValueError(
                f"Sat sequence mismatch: exp {enc.sequence_length}, got {actual_seq}"
            )

    for enc, keys in (
        (model.generation_encoder, ("generation_input",)),
        (model.solar_encoder, ("solar_azimuth", "solar_elevation")),
        (model.datetime_encoder, ("date_sin", "date_cos", "time_sin", "time_cos")),
    ):
        if enc is None:
            continue

        for key in keys:
            if (data := batch.get(key)) is None:
                raise ValueError(f"Model uses '{key}' but it is missing from batch.")

            actual_seq = data.shape[1]

            if actual_seq != enc.sequence_length:
                raise ValueError(
                    f"{key} sequence mismatch: exp {enc.sequence_length}, got {actual_seq}"
                )

    if model.t0_embedding_features is not None:
        if (t0_embedding := batch.get("t0_embedding")) is None:
            raise ValueError("Model uses 't0_embedding' but it is missing from batch.")

        if t0_embedding.shape[1] != model.t0_embedding_features:
            raise ValueError(
                f"t0_embedding features mismatch: exp {model.t0_embedding_features}, "
                f"got {t0_embedding.shape[1]}"
            )

    key = "generation_target"
    if key in batch:
        expected_shape = (batch[key].shape[0], model.output_sequence_length)
        actual_shape = tuple(batch[key].shape)
        if actual_shape != expected_shape:
            raise ValueError(
                f"{key} shape mismatch: expected {expected_shape}, got {actual_shape}"
            )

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
