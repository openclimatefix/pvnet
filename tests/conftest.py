import os

import hydra
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from ocf_data_sampler.config import load_yaml_configuration, save_yaml_configuration
from ocf_data_sampler.datasets import TensorBatch
from omegaconf import OmegaConf

from pvnet.datamodule import PVNetDataModule
from pvnet.models import LateFusionModel, TemporalAttentionModel

_top_test_directory = os.path.dirname(os.path.realpath(__file__))


uk_sat_area = {
    "msg_seviri_rss_3km": {
        "projection": {
            "proj": "geos",
            "lon_0": 9.5,
            "h": 35785831,
            "x_0": 0,
            "y_0": 0,
            "a": 6378169,
            "rf": 295.488065897014,
            "no_defs": None,
            "type": "crs",
        },
    },
}


@pytest.fixture(scope="session")
def session_tmp_path(tmp_path_factory):
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="session")
def sat_zarr_path(session_tmp_path) -> str:
    variables = [
        "IR_016", "IR_039", "IR_087", "IR_097", "IR_108", "IR_120",
        "IR_134", "VIS006", "VIS008", "WV_062", "WV_073",
    ]
    times = pd.date_range("2023-01-01 00:00", "2023-01-01 12:00", freq="5min")
    y = np.linspace(start=4191563, stop=5304712, num=100)
    x = np.linspace(start=15002, stop=-1824245, num=100)

    coords = {
        "channel": variables,
        "time_utc": times,
        "y_geostationary": y,
        "x_geostationary": x,
    }

    data = np.zeros(shape=[len(v) for v in coords.values()], dtype=np.float32)

    ds = xr.Dataset(
        data_vars={"data": (tuple(coords), data)},
        coords=coords,
        attrs={"area": uk_sat_area},
    )

    zarr_path = session_tmp_path / "test_sat.zarr"
    ds.to_zarr(zarr_path, encoding={"data": {"chunks": (len(variables), 10, len(y), len(x))}})

    return zarr_path


@pytest.fixture(scope="session")
def ukv_zarr_path(session_tmp_path) -> str:
    init_times = pd.date_range(start="2023-01-01 00:00", freq="180min", periods=2)
    variables = ["si10", "dswrf", "t", "prate"]
    steps = pd.timedelta_range("0h", "14h", freq="1h")
    x = np.linspace(-239_000, 857_000, 200)
    y = np.linspace(-183_000, 1425_000, 200)
    
    coords = {
        "init_time_utc": init_times,
        "variable": variables,
        "step": steps,
        "x_osgb": x,
        "y_osgb": y,
    }

    data = np.random.uniform(
        low=0,
        high=200,
        size=[len(v) for v in coords.values()],
    ).astype(np.float32)

    ds = xr.Dataset(data_vars={"UKV": (tuple(coords), data)}, coords=coords)

    zarr_path = session_tmp_path / "ukv_nwp.zarr"
    ds.to_zarr(zarr_path, encoding={"UKV": {"chunks": (1, len(variables), len(steps), 50, 50)}})
    return zarr_path


@pytest.fixture(scope="session")
def ecmwf_zarr_path(session_tmp_path) -> str:
    init_times = pd.date_range(start="2023-01-01 00:00", freq="6h", periods=2)
    variables = ["t2m", "dswrf", "mcc"]
    steps = pd.timedelta_range("0h", "14h", freq="1h")
    lons = np.arange(-12.0, 3.0, 0.1)
    lats = np.arange(48.0, 65.0, 0.1)

    coords = {
        "init_time_utc": init_times,
        "variable": variables,
        "step": steps,
        "longitude": lons,
        "latitude": lats,
    }

    data = np.random.uniform(
        low=0,
        high=200,
        size=[len(v) for v in coords.values()],
    ).astype(np.float32)

    ds = xr.Dataset(data_vars={"ECMWF_UK": (tuple(coords), data)}, coords=coords)

    zarr_path = session_tmp_path / "ukv_ecmwf.zarr"
    ds.to_zarr(
        zarr_path, encoding={"ECMWF_UK": {"chunks": (1, len(variables), len(steps), 50, 50)}}
    )
    yield zarr_path


@pytest.fixture(scope="session")
def locations_csv_path(session_tmp_path) -> str:
    location_ids = [str(i) for i in range(318)]
    # Rough UK bounding box
    lat_min, lat_max = 49.9, 58.7
    lon_min, lon_max = -8.6, 1.8

    # Generate random uniform points
    df_locations = pd.DataFrame(
        {
            "location_id": location_ids,
            "longitude": np.random.uniform(lon_min, lon_max, len(location_ids)),
            "latitude": np.random.uniform(lat_min, lat_max, len(location_ids)),
        }
    )

    csv_path = session_tmp_path / "locations.csv"
    df_locations.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture(scope="session")
def generation_zarr_path(session_tmp_path) -> str:

    times = pd.date_range("2023-01-01 00:00", "2023-01-02 00:00", freq="30min")
    location_ids = [str(i) for i in range(318)]

    capacity = np.ones((len(times), len(location_ids)))

    generation = np.random.uniform(0, 200, (len(times), len(location_ids))).astype(np.float32)

    # Build Dataset
    ds_uk = xr.Dataset(
        data_vars={
            "capacity_mwp": (("time_utc", "location_id"), capacity),
            "generation_mw": (("time_utc", "location_id"), generation),
        },
        coords={
            "time_utc": times,
            "location_id": location_ids,
        },
    )

    zarr_path = session_tmp_path / "uk_generation.zarr"
    ds_uk.to_zarr(zarr_path)
    return zarr_path


@pytest.fixture(scope="session")
def data_config_path(
    session_tmp_path, 
    sat_zarr_path, 
    ukv_zarr_path, 
    ecmwf_zarr_path, 
    generation_zarr_path,
    locations_csv_path,
) -> str:  
    
    # Populate the config with the generated data paths
    config = load_yaml_configuration(f"{_top_test_directory}/test_data/data_config.yaml")
    config.nwp["ukv"].zarr_path = str(ukv_zarr_path)
    config.nwp["ecmwf"].zarr_path = str(ecmwf_zarr_path)
    config.satellite.zarr_path = str(sat_zarr_path)
    config.generation.zarr_path = str(generation_zarr_path)
    config.sampling_grid.locations_csv_path = str(locations_csv_path)

    filename = f"{session_tmp_path}/data_config.yaml"
    save_yaml_configuration(config, filename)
    return filename


@pytest.fixture(scope="session")
def datamodule(data_config_path) -> PVNetDataModule:
    dm = PVNetDataModule(
        train_periods=[[None, None]],
        val_periods=[[None, None]],
        configuration=data_config_path,
        batch_size=2,
        num_workers=0,
        prefetch_factor=None,
    )
    dm.setup(stage="fit")
    return dm

@pytest.fixture(scope="session")
def batch(datamodule) -> TensorBatch:
    return next(iter(datamodule.train_dataloader()))


@pytest.fixture(scope="session")
def satellite_batch_component(batch) -> torch.Tensor:
    return batch["satellite"].float()


@pytest.fixture()
def encoder_model_kwargs() -> dict:
    # Used to test encoder model on satellite data
    return {
        "sequence_length": 7,  # 30 minutes of 5 minutely satellite data = 7 time steps
        "image_width_pixels": 24,
        "image_height_pixels": 24,
        "in_channels": 11,
        "out_features": 128,
    }


@pytest.fixture()
def raw_late_fusion_model_kwargs() -> dict:
    return {
        "sat_encoder": {
            "_target_": "pvnet.models.late_fusion.spatiotemporal_encoders.Conv3dEncoder",
            "_partial_": True,
            "sequence_length": 7,
            "in_channels": 11,
            "out_features": 128,
            "n_conv_layers": 6,
            "hidden_channels": 32,
            "image_width_pixels": 24,
            "image_height_pixels": 24,
        },
        "nwp_encoders": {
            "ukv": {
                "_target_": "pvnet.models.late_fusion.spatiotemporal_encoders.Conv3dEncoder",
                "_partial_": True,
                "sequence_length": 11,
                "in_channels": 4,
                "out_features": 128,
                "n_conv_layers": 6,
                "hidden_channels": 32,
                "image_width_pixels": 24,
                "image_height_pixels": 24,
            },
            "ecmwf": {
                "_target_": "pvnet.models.late_fusion.spatiotemporal_encoders.Conv3dEncoder",
                "_partial_": True,
                "sequence_length": 11,
                "in_channels": 3,
                "out_features": 128,
                "n_conv_layers": 2,
                "stride": [1,2,2],
                "hidden_channels": 32,
                "image_width_pixels": 12,
                "image_height_pixels": 12,
            },
        },
        
        "add_location_channel": True,
        "output_network": {
            "_target_": "pvnet.models.late_fusion.output_networks.ResidualLinearNetwork",
            "_partial_": True,
            "fc_hidden_features": 128,
            "n_res_blocks": 6,
            "n_res_block_layers": 2,
            "dropout_frac": 0.0,
        },
        "location_id_mapping": {str(i): i for i in range(318)},
        "location_embedding_dim": 16,
        "generation_encoder": {
            "_target_": "pvnet.models.late_fusion.time_series_encoders.FlattenEncoder",
            "_partial_": True,
            "sequence_length": 3,
        },
        "solar_encoder": {
            "_target_": "pvnet.models.late_fusion.time_series_encoders.LinearEncoder",
            "_partial_": True,
            "sequence_length": 19,
            "out_features": 16,
        },
        "output_sequence_length": 16,
        "output_quantiles": [0.1, 0.5, 0.9],
    }


@pytest.fixture()
def late_fusion_model_kwargs(raw_late_fusion_model_kwargs) -> dict:
    return hydra.utils.instantiate(raw_late_fusion_model_kwargs)


@pytest.fixture()
def late_fusion_model(late_fusion_model_kwargs) -> LateFusionModel:
    return LateFusionModel(**late_fusion_model_kwargs)


@pytest.fixture()
def raw_late_fusion_model_kwargs_generation_history() -> dict:
    return {
        # Set inputs to None/False apart from generation history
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
        "datetime_encoder": {
            "_target_": "pvnet.models.late_fusion.time_series_encoders.LinearEncoder",
            "_partial_": True,
            "sequence_length": 19,
            "out_features": 32,
        },
        "t0_embedding_features": 3,
        "output_sequence_length": 16,
        "output_quantiles": [0.1, 0.5, 0.9],
    }


@pytest.fixture()
def late_fusion_model_kwargs_generation_history(raw_late_fusion_model_kwargs_generation_history) -> dict:
    return hydra.utils.instantiate(raw_late_fusion_model_kwargs_generation_history)


@pytest.fixture()
def late_fusion_model_generation_history(late_fusion_model_kwargs_generation_history) -> LateFusionModel:
    return LateFusionModel(**late_fusion_model_kwargs_generation_history)


@pytest.fixture()
def raw_temporal_attention_model_kwargs() -> dict:
    return {
        "sat_encoder": {
            "_target_": "pvnet.models.temporal_attention.spatiotemporal_encoders.Conv3dEncoder",
            "_partial_": True,
            "sequence_length": 7,
            "in_channels": 11,
            "n_conv_layers": 6,
            "hidden_channels": 32,
            "image_width_pixels": 24,
            "image_height_pixels": 24,
        },
        "nwp_encoders": {
            "ukv": {
                "_target_": (
                    "pvnet.models.temporal_attention.spatiotemporal_encoders.ResidualConv3dEncoder"
                ),
                "_partial_": True,
                "sequence_length": 11,
                "in_channels": 4,
                "n_res_blocks": 2,
                "hidden_channels": 32,
                "image_width_pixels": 24,
                "image_height_pixels": 24,
            },
            "ecmwf": {
                "_target_": "pvnet.models.temporal_attention.spatiotemporal_encoders.Conv3dEncoder",
                "_partial_": True,
                "sequence_length": 11,
                "in_channels": 3,
                "n_conv_layers": 2,
                "stride": [1,2,2],
                "hidden_channels": 32,
                "image_width_pixels": 12,
                "image_height_pixels": 12,
            },
        },
        "add_location_channel": True,
        "attention_network": {
            "_target_": (
                "pvnet.models.temporal_attention.attention_networks.PositionalCrossAttentionNetwork"
            ),
            "_partial_": True,
            "n_heads": 4,
            "dropout_frac": 0.0,
            "key_query_network": {
                "_target_": "pvnet.models.late_fusion.output_networks.ResidualLinearNetwork",
                "_partial_": True,
                "fc_hidden_features": 32,
                "n_res_blocks": 2,
            },
        },
        "output_network": {
            "_target_": "pvnet.models.late_fusion.output_networks.ResidualLinearNetwork",
            "_partial_": True,
            "fc_hidden_features": 128,
            "n_res_blocks": 6,
            "n_res_block_layers": 2,
            "dropout_frac": 0.0,
        },
        "token_size": 64,
        "location_id_mapping": {str(i): i for i in range(318)},
        "location_embedding_dim": 16,
        "generation_encoder": {
            "_target_": "pvnet.models.temporal_attention.time_series_encoders.LinearPatchEncoder",
            "_partial_": True,
            "sequence_length": 3,
            "patch_length": 2,
            "stride": 1,
        },
        "solar_encoder": {
            "_target_": "pvnet.models.temporal_attention.time_series_encoders.LinearPatchEncoder",
            "_partial_": True,
            "sequence_length": 19,
            "patch_length": 1,
            "stride": 1,
        },
        "output_sequence_length": 16,
        "output_quantiles": [0.1, 0.5, 0.9],
    }


@pytest.fixture()
def temporal_attention_model_kwargs(raw_temporal_attention_model_kwargs) -> dict:
    return hydra.utils.instantiate(raw_temporal_attention_model_kwargs)


@pytest.fixture()
def temporal_attention_model(temporal_attention_model_kwargs) -> TemporalAttentionModel:
    return TemporalAttentionModel(**temporal_attention_model_kwargs)


@pytest.fixture()
def raw_temporal_attention_model_kwargs_generation_history(
    raw_temporal_attention_model_kwargs,
) -> dict:
    return {
        **raw_temporal_attention_model_kwargs,
        # Set inputs to None/False apart from generation history, datetimes and the t0 embedding
        "sat_encoder": None,
        "nwp_encoders": None,
        "add_location_channel": False,
        "location_id_mapping": None,
        "location_embedding_dim": None,
        "solar_encoder": None,
        "datetime_encoder": {
            "_target_": "pvnet.models.temporal_attention.time_series_encoders.LinearPatchEncoder",
            "_partial_": True,
            "sequence_length": 19,
            "patch_length": 4,
            "stride": 4,
        },
        "t0_embedding_features": 3,
    }


@pytest.fixture()
def temporal_attention_model_generation_history(
    raw_temporal_attention_model_kwargs_generation_history,
) -> TemporalAttentionModel:
    return TemporalAttentionModel(
        **hydra.utils.instantiate(raw_temporal_attention_model_kwargs_generation_history)
    )


@pytest.fixture
def trainer_cfg():
    def _make(trainer_dict):
        return OmegaConf.create({"trainer": trainer_dict})
    return _make
