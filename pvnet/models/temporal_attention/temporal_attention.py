"""Model which combines information from different sources over time using attention"""

from functools import partial

import torch
from ocf_data_sampler.datasets import TensorBatch
from torch import nn

from pvnet.models.base_model import BaseModel
from pvnet.models.late_fusion.late_fusion import LocationChannelEmbedding
from pvnet.models.late_fusion.output_networks import OutputNetwork
from pvnet.models.temporal_attention.attention_networks import AttentionNetwork
from pvnet.models.temporal_attention.spatiotemporal_encoders import SpatiotemporalTokenEncoder
from pvnet.models.temporal_attention.time_series_encoders import TimeSeriesTokenEncoder


class TemporalAttentionModel(BaseModel):
    """Neural network which combines information from different sources using attention

    Architecture is roughly as follows:

    - Satellite data, if included, is put through an encoder which transforms it from 4D, with time,
        channel, x, and y dimensions, to a sequence of tokens over time.
    - NWP, if included, is put through a similar encoder.
    - Generation history, solar position and datetime features, if included, are each put
        through a time series encoder which transforms them into a sequence of tokens over time.
    - An attention network maps the tokens from all sources onto one feature vector for each
        forecast horizon. The t0 embedding*, which tells it where t0 falls between the time steps
        of each source, is passed to the attention network.
    - The location ID embedding* is concatenated onto the feature vector of each horizon. A
        shared output network then makes the forecast for each horizon.

    * if included

    An embedding of the location ID can also be appended to the satellite and NWP inputs as an
    extra channel.
    """

    def __init__(
        self,
        *,
        output_network: partial[OutputNetwork],
        attention_network: partial[AttentionNetwork],
        output_sequence_length: int,
        output_quantiles: list[float],
        token_size: int,
        sat_encoder: partial[SpatiotemporalTokenEncoder] | None = None,
        nwp_encoders: dict[str, partial[SpatiotemporalTokenEncoder]] | None = None,
        generation_encoder: partial[TimeSeriesTokenEncoder] | None = None,
        solar_encoder: partial[TimeSeriesTokenEncoder] | None = None,
        datetime_encoder: partial[TimeSeriesTokenEncoder] | None = None,
        location_id_mapping: dict[str, int] | None = None,
        location_embedding_dim: int | None = None,
        add_location_channel: bool = False,
        t0_embedding_features: int | None = None,
    ):
        """Neural network which combines information from different sources using attention.

        Notes:
            All component arguments are `functools.partial` objects, as produced by hydra's
            `_partial_: True`. The model calls them with the remaining size arguments. For
            `sat_encoder` and `nwp_encoders`, the `in_channels` keyword gives the number of data
            channels, and the model adds one when `add_location_channel` is True.

        Args:
            output_network: A partially instantiated pytorch Module class used to make the
                forecast for each horizon from that horizon's features.
            attention_network: A partially instantiated attention network used to map the
                encoded tokens onto the forecast horizons.
            output_sequence_length: Number of time steps in the generation target, which the model
                forecasts.
            output_quantiles: A list of float (0.0, 1.0) quantiles to predict values for. Must
                include 0.5, which is used as the point prediction. Use [0.5] to train on MAE.
            token_size: Number of features in each token output by the encoders.
            sat_encoder: A partially instantiated pytorch Module class used to encode the satellite
                data from 4D into a sequence of tokens.
            nwp_encoders: A dictionary of partially instantiated pytorch Module class used to
                encode the NWP data from 4D into a sequence of tokens from different sources.
            generation_encoder: A partially instantiated time series encoder used to encode the
                generation history into a sequence of tokens. Not used if None.
            solar_encoder: A partially instantiated time series encoder used to encode the solar
                azimuth and elevation into a sequence of tokens. Not used if None.
            datetime_encoder: A partially instantiated time series encoder used to encode the sine
                and cosine of dates and times into a sequence of tokens. Not used if None.
            location_id_mapping: A dictionary mapping each location ID to an embedding index.
                Required if `location_embedding_dim` is set or `add_location_channel` is
                True.
            location_embedding_dim: Number of embedding dimensions to use for location ID.
            add_location_channel: Add a channel to the NWP and satellite data with the
                embedding of the location ID.
            t0_embedding_features: Number of features in the init-time (t0) embedding computed by
                the data sampler, which is passed to the attention network. Must match the
                sampler's t0 embedding configuration. Not used if None.
        """
        super().__init__(
            output_sequence_length=output_sequence_length,
            output_quantiles=output_quantiles,
        )

        self.location_id_mapping = location_id_mapping
        self.add_location_channel = add_location_channel
        self.t0_embedding_features = t0_embedding_features

        # Both the ID embedding and the location channels index by location
        uses_location_index = location_embedding_dim is not None or self.add_location_channel
        if uses_location_index and self.location_id_mapping is None:
            raise ValueError(
                "location_id_mapping is required when location_embedding_dim is set or "
                "add_location_channel is True"
            )

        if self.location_id_mapping is not None:
            num_embeddings = max(self.location_id_mapping.values()) + 1

        # Number of tokens from each source, in the order they are passed to the attention network
        num_tokens_per_source = {}

        self.sat_encoder = None
        if sat_encoder is not None:
            self.sat_encoder = sat_encoder(
                in_channels=sat_encoder.keywords["in_channels"] + int(add_location_channel),
                out_features=token_size,
            )
            if add_location_channel:
                self.sat_location_channel = LocationChannelEmbedding(
                    num_embeddings,
                    self.sat_encoder.sequence_length,
                    self.sat_encoder.image_width_pixels,
                    self.sat_encoder.image_height_pixels,
                )

            num_tokens_per_source["satellite"] = self.sat_encoder.num_tokens

        self.nwp_encoders = None
        if nwp_encoders:
            self.nwp_encoders = nn.ModuleDict()
            if add_location_channel:
                self.nwp_location_channels = nn.ModuleDict()

            for nwp_source in nwp_encoders:
                self.nwp_encoders[nwp_source] = nwp_encoders[nwp_source](
                    in_channels=(
                        nwp_encoders[nwp_source].keywords["in_channels"]
                        + int(add_location_channel)
                    ),
                    out_features=token_size,
                )
                if add_location_channel:
                    self.nwp_location_channels[nwp_source] = LocationChannelEmbedding(
                        num_embeddings,
                        self.nwp_encoders[nwp_source].sequence_length,
                        self.nwp_encoders[nwp_source].image_width_pixels,
                        self.nwp_encoders[nwp_source].image_height_pixels,
                    )

                num_tokens_per_source[f"nwp/{nwp_source}"] = (
                    self.nwp_encoders[nwp_source].num_tokens
                )

        # The channels of each time series are fixed by the batch layout, so are set here: one
        # for generation, azimuth and elevation for solar, and date/time sine/cosine for datetimes
        self.generation_encoder = None
        if generation_encoder is not None:
            self.generation_encoder = generation_encoder(in_channels=1, out_features=token_size)
            num_tokens_per_source["generation"] = self.generation_encoder.num_tokens

        self.solar_encoder = None
        if solar_encoder is not None:
            self.solar_encoder = solar_encoder(in_channels=2, out_features=token_size)
            num_tokens_per_source["solar"] = self.solar_encoder.num_tokens

        self.datetime_encoder = None
        if datetime_encoder is not None:
            self.datetime_encoder = datetime_encoder(in_channels=4, out_features=token_size)
            num_tokens_per_source["datetime"] = self.datetime_encoder.num_tokens

        if len(num_tokens_per_source) == 0:
            raise ValueError("At least one encoder is required")

        self.attention_network = attention_network(
            output_sequence_length=self.output_sequence_length,
            num_tokens_per_source=num_tokens_per_source,
            in_features=token_size,
            t0_embedding_features=self.t0_embedding_features,
        )

        # Number of input features to the output network for each forecast horizon
        features_per_horizon = token_size

        self.location_embedding = None
        if location_embedding_dim is not None:
            self.location_embedding = nn.Embedding(
                num_embeddings=num_embeddings,
                embedding_dim=location_embedding_dim,
            )
            features_per_horizon += location_embedding_dim

        self.output_network = output_network(
            in_features=features_per_horizon,
            out_features=len(self.output_quantiles),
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

        # Each value has shape (batch_size, num_tokens, token_size)
        tokens: dict[str, torch.Tensor] = {}

        if self.sat_encoder is not None:
            # Shape: batch_size, seq_length, channel, x, y
            satellite_inputs = x["satellite"]

            if self.add_location_channel:
                satellite_inputs = self.sat_location_channel(satellite_inputs, location_ids)

            tokens["satellite"] = self.sat_encoder(satellite_inputs)

        if self.nwp_encoders is not None:
            for nwp_source in self.nwp_encoders:
                # Shape: batch_size, seq_length, channel, x, y
                nwp_inputs = x["nwp"][nwp_source]

                if self.add_location_channel:
                    nwp_inputs = self.nwp_location_channels[nwp_source](nwp_inputs, location_ids)

                tokens[f"nwp/{nwp_source}"] = self.nwp_encoders[nwp_source](nwp_inputs)

        if self.generation_encoder is not None:
            # Shape: batch_size, seq_length, channel
            generation_inputs = x["generation_input"].unsqueeze(-1)
            tokens["generation"] = self.generation_encoder(generation_inputs)

        if self.solar_encoder is not None:
            # Shape: batch_size, seq_length, channel
            solar_inputs = torch.stack([x["solar_azimuth"], x["solar_elevation"]], dim=-1)
            tokens["solar"] = self.solar_encoder(solar_inputs)

        if self.datetime_encoder is not None:
            # Shape: batch_size, seq_length, channel
            datetime_inputs = torch.stack(
                [x[k] for k in ["date_sin", "date_cos", "time_sin", "time_cos"]],
                dim=-1,
            )
            tokens["datetime"] = self.datetime_encoder(datetime_inputs)

        t0_embedding = None
        if self.t0_embedding_features is not None:
            # Shape: batch_size, t0_embedding_features
            t0_embedding = x["t0_embedding"]

        # Shape: batch_size, output_sequence_length, token_size
        horizon_features = [self.attention_network(tokens, t0_embedding)]

        if self.location_embedding is not None:
            location_embedding = self.location_embedding(location_ids)
            horizon_features.append(
                location_embedding.unsqueeze(1).expand(-1, self.output_sequence_length, -1)
            )

        # Shape: batch_size, output_sequence_length, features_per_horizon
        all_features = torch.cat(horizon_features, dim=2)

        # The output network is shared across horizons, so flatten the batch and horizon dimensions
        out = self.output_network(all_features.flatten(0, 1))

        # Shape: batch_size, seq_length, num_quantiles
        return out.reshape(
            all_features.shape[0], self.output_sequence_length, len(self.output_quantiles)
        )
