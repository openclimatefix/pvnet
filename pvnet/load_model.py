"""Load a model from its checkpoint directory"""

import glob
import os

import hydra
import torch
import yaml

from pvnet.models.ensemble import Ensemble
from pvnet.utils import (
    DATA_CONFIG_NAME,
    FULL_CONFIG_NAME,
    LOCATIONS_NAME,
    MODEL_CONFIG_NAME,
)


def get_model_from_checkpoints(
    checkpoint_dir_paths: list[str],
    val_best: bool = True,
) -> tuple[torch.nn.Module, dict, str, str, str]:
    """Load a model from its checkpoint directory

    Returns:
        tuple:
            model: nn.Module of pretrained model.
            model_config: path to model config used to train the model.
            data_config: path to data config used to create samples for the model.
            locations: path to locations CSV used to create samples for the model.
            experiment_configs: path to the full experimental config.

    """
    is_ensemble = len(checkpoint_dir_paths) > 1

    model_configs = []
    models = []
    data_configs = []
    locations_paths = []
    experiment_configs = []

    for path in checkpoint_dir_paths:

        # Load lightning training module
        with open(f"{path}/{MODEL_CONFIG_NAME}") as cfg:
            model_config = yaml.load(cfg, Loader=yaml.FullLoader)

        lightning_module = hydra.utils.instantiate(model_config)

        if val_best:
            # Only one epoch (best) saved per model
            files = glob.glob(f"{path}/epoch*.ckpt")
            if len(files) != 1:
                raise ValueError(
                    f"Found {len(files)} checkpoints @ {path}/epoch*.ckpt. Expected one."
                )
            checkpoint = torch.load(files[0], map_location="cpu", weights_only=True)
        else:
            checkpoint = torch.load(f"{path}/last.ckpt", map_location="cpu", weights_only=True)

        lightning_module.load_state_dict(state_dict=checkpoint["state_dict"])

        # Extract the model from the lightning module
        models.append(lightning_module.model)
        model_configs.append(model_config["model"])

        # Store the data config used for the model
        data_config = f"{path}/{DATA_CONFIG_NAME}"
        if os.path.isfile(data_config):
            data_configs.append(data_config)
        else:
            raise FileNotFoundError(f"File {data_config} does not exist")

        # Store the locations CSV used for the model
        locations_paths.append(f"{path}/{LOCATIONS_NAME}")

        # Store the full experiment config used to train the model
        experiment_configs.append(f"{path}/{FULL_CONFIG_NAME}")

    if is_ensemble:
        model_config = {
            "_target_": "pvnet.models.ensemble.Ensemble",
            "model_list": model_configs,
        }
        model = Ensemble(model_list=models)

    else:
        model_config = model_configs[0]
        model = models[0]

    # Assume if using an ensemble that the members were trained on the same input data
    data_config = data_configs[0]
    locations_path = locations_paths[0]

    # TODO: How should we save the experimental configs if we had an ensemble?
    experiment_config = experiment_configs[0]

    return model, model_config, data_config, locations_path, experiment_config
