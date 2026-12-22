# PVNet

[![tags badge](https://img.shields.io/github/v/tag/openclimatefix/PVNet?include_prereleases&sort=semver&color=FFAC5F)](https://github.com/openclimatefix/PVNet/tags)
[![ease of contribution: hard](https://img.shields.io/badge/ease%20of%20contribution:%20hard-bb2629)](https://github.com/openclimatefix/ocf-meta-repo?tab=readme-ov-file#overview-of-ocfs-nowcasting-repositories)

This project is used for training PVNet and running PVNet on live data.

PVNet is a multi-modal late-fusion model for predicting renewable energy generation from weather
data. The NWP (Numerical Weather Prediction) and satellite data are sent through a neural network
which encodes them down to 1D intermediate representations. These are concatenated together with
recent generation, the calculated solar coordinates (azimuth and elevation), datetime features and
the location ID, which has been put through an embedding layer. This 1D concatenated feature vector
is put through an output network which outputs quantile predictions of future generation.

Samples are created by [ocf-data-sampler](https://github.com/openclimatefix/ocf-data-sampler).


## Experiments

Our paper based on this repo was accepted into the Tackling Climate Change with Machine Learning
workshop at ICLR 2024 and can be viewed [here](https://www.climatechange.ai/papers/iclr2024/46).

Some more structured notes on experiments we have performed with PVNet are
[here](https://docs.google.com/document/d/1VumDwWd8YAfvXbOtJEv3ZJm_FHQDzrKXR0jU9vnvGQg).


## Installation

PVNet requires Python 3.12 or later. We use [uv](https://docs.astral.sh/uv/) to manage the
environment. The commit history is extensive, so a shallow clone saves download time:

```bash
git clone --depth 1 git@github.com:openclimatefix/PVNet.git
cd PVNet
uv sync
```

`uv sync` creates a `.venv` with PVNet installed in editable mode, along with the training and
development dependencies. Run commands inside it with `uv run`, e.g. `uv run python run.py`, or
activate it with `source .venv/bin/activate`.

### Developing ocf-data-sampler alongside PVNet

To use a local clone of ocf-data-sampler, install it in editable mode into PVNet's environment:

```bash
git clone git@github.com:openclimatefix/ocf-data-sampler.git
uv pip install -e ../ocf-data-sampler
```

Note that `uv sync` and `uv run` will reinstall the locked version; use `uv run --no-sync` or the
activated environment to keep your local copy.


## Getting started with training PVNet

Before running any code in PVNet, copy the example configuration to a `configs` directory:

```bash
cp -r configs.example configs
```

You will be making local amendments to these configs; the `configs` directory is ignored by git.
Search for `PLACEHOLDER` to find the values that need to be set. See the
[configs.example README](configs.example/readme.md) for more info.

### Data

PVNet needs generation data and a CSV of locations. NWP and satellite data are optional, but each
source used must have a matching encoder in the model config. See
[ocf-data-sampler](https://github.com/openclimatefix/ocf-data-sampler) for the expected input
formats.

### Configuration

Update the following before training:

1. `configs/datamodule/configuration/example_configuration.yaml` describes the data sources. Set
   the `PLACEHOLDER` paths and remove the sources you are not using.
2. `configs/datamodule/default.yaml`:
    - Set `configuration` to the full path of your data configuration file.
    - Adjust `train_periods` and `val_periods` to the data you have. Periods are start-inclusive
      and end-exclusive, and `null` leaves a bound open.
3. `configs/model/late_fusion.yaml` must match the data configuration. The same applies to
   `configs/model/temporal_attention.yaml`, which you can select with `model=temporal_attention`:
    - Keep one encoder per data source, with `nwp_encoders` keyed by the same names as the NWP
      sources.
    - Set each encoder's `sequence_length` to the number of time steps in that source's window, and
      `in_channels`, `image_width_pixels` and `image_height_pixels` to its channel count and image
      size.
    - Set `output_sequence_length` to the number of steps in the generation target window.
    - Set `t0_embedding_features` to match the configured `t0_embedding`.
    - Set `location_id_mapping` to map each location ID in your locations CSV to an embedding index.
4. `configs/logger/wandb.yaml`: set your Weights & Biases project, or choose a different logger.

`configs/trainer/default.yaml` uses `accelerator: auto`, which trains on a GPU when one is
available.

The defaults in `configs/config.yaml` select which of these files are used. If you add your own
config files, update these defaults or override them on the command line.

### Training

```bash
python run.py
```

You can override any setting with Hydra, e.g.:

```bash
python run.py datamodule.configuration="/FULL/PATH/PVNet/configs/datamodule/configuration/my_configuration.yaml"
```

or run a saved experiment config from `configs/experiment`:

```bash
python run.py experiment=example_simple
```


## Evaluation

After training, you can compare the validation MAE of runs logged to Weights & Biases with
[`scripts/mae_analysis.py`](scripts/mae_analysis.py). Once trained, you can push the model
checkpoints to Hugging Face with
[`scripts/checkpoint_to_huggingface.py`](scripts/checkpoint_to_huggingface.py). The same script
can save the best checkpoint locally using `--local-path` with `--no-push-to-hub`.

If you have trained a PVNet model and have a saved checkpoint, instructions for running and
evaluating a backtest are in
[ml-tooling](https://github.com/openclimatefix/ml-tooling/tree/main/backtests) (internal to OCF).


## Testing

```bash
uv run pytest tests
```
