"""The default composite model architecture for PVNet"""

from functools import partial

import torch
from ocf_data_sampler.datasets import TensorBatch
from torch import nn

from pvnet.models.base_model import BaseModel
from pvnet.models.late_fusion.output_networks import OutputNetwork
from pvnet.models.late_fusion.spatiotemporal_encoders import SpatiotemporalEncoder
from pvnet.models.late_fusion.time_series_encoders import TimeSeriesEncoder


class LocationChannelEmbedding(nn.Module):
    """An embedding layer which concatenates an ID embedding as a new channel onto 4D inputs."""

    def __init__(
        self,
        num_embeddings: int,
        sequence_length: int,
        image_width_pixels: int,
        image_height_pixels: int,
        **kwargs,
    ):
        """An embedding layer which concatenates an ID embedding as a new channel onto 4D inputs.

        The embedding is a single 2D image and is appended as a new channel at each time step of
        inputs with shape (batch_size, sequence_length, channels, x, y).

        Args:
            num_embeddings: Size of the dictionary of embeddings
            sequence_length: The time sequence length of the data.
            image_width_pixels: The size of the image's x dimension.
            image_height_pixels: The size of the image's y dimension.
            **kwargs: See `torch.nn.Embedding` for more possible arguments.
        """
        super().__init__()
        self.image_width_pixels = image_width_pixels
        self.image_height_pixels = image_height_pixels
        self.sequence_length = sequence_length
        self._embed = nn.Embedding(
            num_embeddings=num_embeddings,
            embedding_dim=image_width_pixels * image_height_pixels,
            **kwargs,
        )

    def forward(self, x: torch.Tensor, location_ids: torch.Tensor) -> torch.Tensor:
        """Append ID embedding to image"""
        emb = self._embed(location_ids)
        emb = emb.reshape((-1, 1, 1, self.image_width_pixels, self.image_height_pixels))
        emb = emb.repeat(1, self.sequence_length, 1, 1, 1)
        return torch.cat((x, emb), dim=2)


class LateFusionModel(BaseModel):
    """Neural network which combines information from different sources

    Architecture is roughly as follows:

    - Satellite data, if included, is put through an encoder which transforms it from 4D, with time,
        channel, x, and y dimensions to become a 1D feature vector.
    - NWP, if included, is put through a similar encoder.
    - Generation history, solar position and datetime features, if included, are each put
        through a time series encoder.
    - The satellite features*, NWP features*, time series features*, location ID embedding*, and
        t0 embedding* are concatenated into a 1D feature vector and passed through another neural
        network to combine them and produce a forecast.

    * if included
    """

    def __init__(
        self,
        *,
        output_network: partial[OutputNetwork],
        output_sequence_length: int,
        output_quantiles: list[float],
        sat_encoder: partial[SpatiotemporalEncoder] | None = None,
        nwp_encoders: dict[str, partial[SpatiotemporalEncoder]] | None = None,
        generation_encoder: partial[TimeSeriesEncoder] | None = None,
        solar_encoder: partial[TimeSeriesEncoder] | None = None,
        datetime_encoder: partial[TimeSeriesEncoder] | None = None,
        location_id_mapping: dict[str, int] | None = None,
        location_embedding_dim: int | None = None,
        add_location_channel: bool = False,
        t0_embedding_features: int | None = None,
    ):
        """Neural network which combines information from different sources.

        Notes:
            All component arguments are `functools.partial` objects, as produced by hydra's
            `_partial_: True`. The model calls them with the remaining size arguments. For
            `sat_encoder` and `nwp_encoders`, the `in_channels` keyword gives the number of data
            channels, and the model adds one when `add_location_channel` is True.

        Args:
            output_network: A partially instantiated pytorch Module class used to combine the 1D
                features to produce the forecast.
            output_sequence_length: Number of time steps in the generation target, which the model
                forecasts.
            output_quantiles: A list of float (0.0, 1.0) quantiles to predict values for. Must
                include 0.5, which is used as the point prediction. Use [0.5] to train on MAE.
            sat_encoder: A partially instantiated pytorch Module class used to encode the satellite
                data from 4D into a 1D feature vector.
            nwp_encoders: A dictionary of partially instantiated pytorch Module class used to
                encode the NWP data from 4D into a 1D feature vector from different sources.
            generation_encoder: A partially instantiated time series encoder used to encode the
                generation history. Not used if None.
            solar_encoder: A partially instantiated time series encoder used to encode the solar
                azimuth and elevation. Not used if None.
            datetime_encoder: A partially instantiated time series encoder used to encode the sine
                and cosine of dates and times. Not used if None.
            location_id_mapping: A dictionary mapping each location ID to an embedding index.
                Required if `location_embedding_dim` is set or `add_location_channel` is
                True.
            location_embedding_dim: Number of embedding dimensions to use for location ID.
            add_location_channel: Add a channel to the NWP and satellite data with the
                embedding of the location ID.
            t0_embedding_features: Number of features in the init-time (t0) embedding computed by
                the data sampler. Must match the sampler's t0 embedding configuration. Not used if
                None.
        """
        super().__init__(
            output_sequence_length=output_sequence_length,
            output_quantiles=output_quantiles,
        )

        self.t0_embedding_features = t0_embedding_features
        self.location_id_mapping = location_id_mapping
        self.add_location_channel = add_location_channel

        # Both the ID embedding and the location channels index by location
        uses_location_index = location_embedding_dim is not None or self.add_location_channel
        if uses_location_index and self.location_id_mapping is None:
            raise ValueError(
                "location_id_mapping is required when location_embedding_dim is set or "
                "add_location_channel is True"
            )

        if self.location_id_mapping is not None:
            num_embeddings = max(self.location_id_mapping.values()) + 1

        # Number of features expected by the output_network
        # Add to this as network pieces are constructed
        fusion_input_features = 0

        self.sat_encoder = None
        if sat_encoder is not None:
            self.sat_encoder = sat_encoder(
                in_channels=sat_encoder.keywords["in_channels"] + int(add_location_channel),
            )
            if add_location_channel:
                self.sat_location_channel = LocationChannelEmbedding(
                    num_embeddings,
                    self.sat_encoder.sequence_length,
                    self.sat_encoder.image_width_pixels,
                    self.sat_encoder.image_height_pixels,
                )

            fusion_input_features += self.sat_encoder.out_features

        self.nwp_encoders = None
        if nwp_encoders is not None and len(nwp_encoders) != 0:
            self.nwp_encoders = torch.nn.ModuleDict()
            if add_location_channel:
                self.nwp_location_channels = torch.nn.ModuleDict()

            for nwp_source in nwp_encoders:
                self.nwp_encoders[nwp_source] = nwp_encoders[nwp_source](
                    in_channels=(
                        nwp_encoders[nwp_source].keywords["in_channels"]
                        + int(add_location_channel)
                    ),
                )
                if add_location_channel:
                    self.nwp_location_channels[nwp_source] = LocationChannelEmbedding(
                        num_embeddings,
                        self.nwp_encoders[nwp_source].sequence_length,
                        self.nwp_encoders[nwp_source].image_width_pixels,
                        self.nwp_encoders[nwp_source].image_height_pixels,
                    )

                fusion_input_features += self.nwp_encoders[nwp_source].out_features

        self.location_embedding = None
        if location_embedding_dim is not None:
            self.location_embedding = nn.Embedding(
                num_embeddings=num_embeddings,
                embedding_dim=location_embedding_dim,
            )

            fusion_input_features += location_embedding_dim

        # The channels of each time series are fixed by the batch layout, so are set here: one
        # for generation, azimuth and elevation for solar, and date/time sine/cosine for datetimes
        self.generation_encoder = (
            None if generation_encoder is None else generation_encoder(in_channels=1)
        )
        self.solar_encoder = None if solar_encoder is None else solar_encoder(in_channels=2)
        self.datetime_encoder = (
            None if datetime_encoder is None else datetime_encoder(in_channels=4)
        )

        for encoder in (self.generation_encoder, self.solar_encoder, self.datetime_encoder):
            if encoder is not None:
                fusion_input_features += encoder.out_features

        if self.t0_embedding_features is not None:
            fusion_input_features += self.t0_embedding_features

        self.output_network = output_network(
            in_features=fusion_input_features,
            out_features=self.num_output_features,
        )

    @torch.compiler.disable
    def _get_location_indices(self, x: TensorBatch) -> torch.Tensor:
        """Map the batch's location IDs to their embedding indices.

        torch.compile is disabled for this method, and it takes the whole batch rather than the
        location IDs. The location IDs are a list of strings that changes with each batch, which
        would otherwise make torch.compile recompile the model on each iteration.
        """
        # eg: x["location_id"] = ["abc"] with location_id_mapping = {"abc": 0}, would give [0]
        return torch.tensor(
            [self.location_id_mapping[i] for i in x["location_id"]],
            device=x["t0"].device,
            dtype=torch.int64,
        )

    def forward(self, x: TensorBatch) -> torch.Tensor:
        """Run model forward"""

        if self.location_embedding is not None or self.add_location_channel:
            location_ids = self._get_location_indices(x)

        # Each value has shape (batch_size, features). They are concatenated in insertion order,
        # which must stay fixed for trained weights to line up.
        encoded_features: dict[str, torch.Tensor] = {}

        if self.sat_encoder is not None:
            # Shape: batch_size, seq_length, channel, x, y
            satellite_inputs = x["satellite"]

            if self.add_location_channel:
                satellite_inputs = self.sat_location_channel(satellite_inputs, location_ids)

            encoded_features["satellite"] = self.sat_encoder(satellite_inputs)

        if self.nwp_encoders is not None:
            for nwp_source in self.nwp_encoders:
                # Shape: batch_size, seq_length, channel, x, y
                nwp_inputs = x["nwp"][nwp_source]

                if self.add_location_channel:
                    nwp_inputs = self.nwp_location_channels[nwp_source](nwp_inputs, location_ids)

                encoded_features[f"nwp/{nwp_source}"] = self.nwp_encoders[nwp_source](nwp_inputs)

        if self.generation_encoder is not None:
            # Shape: batch_size, seq_length, channel
            generation_inputs = x["generation_input"].unsqueeze(-1)
            encoded_features["generation"] = self.generation_encoder(generation_inputs)

        if self.location_embedding is not None:
            encoded_features["location_id"] = self.location_embedding(location_ids)

        if self.solar_encoder is not None:
            # Shape: batch_size, seq_length, channel
            solar_inputs = torch.stack([x["solar_azimuth"], x["solar_elevation"]], dim=-1)
            encoded_features["solar"] = self.solar_encoder(solar_inputs)

        if self.datetime_encoder is not None:
            # Shape: batch_size, seq_length, channel
            datetime_inputs = torch.stack(
                [x[k] for k in ["date_sin", "date_cos", "time_sin", "time_cos"]],
                dim=-1,
            )
            encoded_features["datetime"] = self.datetime_encoder(datetime_inputs)

        if self.t0_embedding_features is not None:
            encoded_features["t0_embedding"] = x["t0_embedding"]

        all_features = torch.cat(list(encoded_features.values()), dim=1)
        out = self.output_network(all_features)

        # Shape: batch_size, seq_length, num_quantiles
        return out.reshape(out.shape[0], self.output_sequence_length, len(self.output_quantiles))
