"""Networks which use attention to map input tokens onto the forecast horizons"""

from abc import ABCMeta, abstractmethod
from collections.abc import Callable
from functools import partial

import torch
from torch import nn

from pvnet.models.late_fusion.output_networks import OutputNetwork


class AttentionNetwork(nn.Module, metaclass=ABCMeta):
    """Abstract class for a network which maps input tokens onto the forecast horizons.

    The network takes a dictionary of tokens from each input source, each with shape
    (batch_size, num_tokens, in_features), and the t0 embedding, with shape
    (batch_size, t0_embedding_features), if used. It returns an output of shape
    (batch_size, output_sequence_length, in_features).
    """

    def __init__(
        self,
        output_sequence_length: int,
        num_tokens_per_source: dict[str, int],
        in_features: int,
        t0_embedding_features: int | None,
    ):
        """Abstract class for a network which maps input tokens onto the forecast horizons.

        Args:
            output_sequence_length: The number of forecast horizons.
            num_tokens_per_source: The number of tokens from each input source. The
                keys must match those of the input dictionary.
            in_features: Number of features in each token.
            t0_embedding_features: Number of features in the t0 embedding. None if the t0
                embedding is not used.
        """
        super().__init__()
        self.output_sequence_length = output_sequence_length
        self.num_tokens_per_source = num_tokens_per_source
        self.in_features = in_features
        self.t0_embedding_features = t0_embedding_features

    @abstractmethod
    def forward(
        self,
        x: dict[str, torch.Tensor],
        t0_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run model forward"""


class CrossAttentionEncoderBlock(nn.Module):
    """Pre-norm cross-attention layer with a residual connection on the query."""

    def __init__(
        self,
        n_heads: int,
        in_features: int,
        dropout_frac: float,
        norm_layer: Callable[..., nn.Module] = partial(nn.LayerNorm, eps=1e-6),
    ):
        """Pre-norm cross-attention layer with a residual connection on the query.

        Args:
            n_heads: Number of attention heads.
            in_features: Number of features in the query, key and value.
            dropout_frac: Dropout probability on the attention weights.
            norm_layer: Normalisation layer applied to the query and key.
        """
        super().__init__()

        self.ln_query = norm_layer(in_features)
        self.ln_key = norm_layer(in_features)
        self.attention_layer = nn.MultiheadAttention(
            embed_dim=in_features,
            num_heads=n_heads,
            dropout=dropout_frac,
            batch_first=True,
        )

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """Run model forward.

        Returns:
            The output with the shape of the query.
        """
        x, _ = self.attention_layer(
            query=self.ln_query(query),
            key=self.ln_key(key),
            value=value,
            need_weights=False,
        )

        return x + query


class PositionalCrossAttentionNetwork(AttentionNetwork):
    """Cross-attention from forecast horizons to input tokens, based on their positions and t0.

    The queries are computed only from the position of each forecast horizon and, if used, the
    t0 embedding. The keys are computed only from the source and position of each input token.
    The input tokens are used only as the values. So the attention weights are learned and can
    vary with t0, but do not depend on the input data.

    The t0 embedding lets the weights shift with the position of t0 between the time steps of
    each source. For example, so that the forecast horizons can interpolate between hourly NWP
    steps differently for t0 times on and between the hour.
    """

    def __init__(
        self,
        output_sequence_length: int,
        num_tokens_per_source: dict[str, int],
        in_features: int,
        t0_embedding_features: int | None,
        *,
        n_heads: int,
        dropout_frac: float,
        key_query_network: partial[OutputNetwork],
        norm_layer: Callable[..., nn.Module] = partial(nn.LayerNorm, eps=1e-6),
    ):
        """Cross-attention from forecast horizons to input tokens, based on their positions and t0.

        Args:
            output_sequence_length: The number of forecast horizons.
            num_tokens_per_source: The number of tokens from each input source. The
                keys must match those of the input dictionary.
            in_features: Number of features in each token.
            t0_embedding_features: Number of features in the t0 embedding. None if the t0
                embedding is not used, in which case the queries depend only on the horizon
                positions.
            n_heads: Number of attention heads.
            dropout_frac: Dropout probability on the attention weights.
            key_query_network: A partially instantiated network used to compute the keys and
                queries from the positional inputs.
            norm_layer: Normalisation layer applied to the query and key.
        """
        super().__init__(
            output_sequence_length, num_tokens_per_source, in_features, t0_embedding_features
        )

        # Positional inputs for the queries, shape: 1, output_sequence_length, 1
        self.register_buffer(
            "horizon_positions",
            torch.linspace(start=-1, end=1, steps=output_sequence_length).reshape(1, -1, 1),
        )

        # Positional inputs for the keys, shape: 1, total number of tokens, num_sources. Each
        # source has its own column, which runs from -1 to 1 over that source's tokens and
        # is 0 for the tokens of the other sources.
        num_sources = len(num_tokens_per_source)
        token_positions = []
        for i, num_tokens in enumerate(num_tokens_per_source.values()):
            positions = torch.zeros(num_tokens, num_sources)
            positions[:, i] = torch.linspace(start=-1, end=1, steps=num_tokens)
            token_positions.append(positions)

        self.register_buffer("token_positions", torch.cat(token_positions, dim=0).unsqueeze(0))

        self.cross_attention_layer = CrossAttentionEncoderBlock(
            n_heads,
            in_features,
            dropout_frac,
            norm_layer,
        )

        # The query inputs are the horizon position, followed by the t0 embedding if used
        query_in_features = 1 if t0_embedding_features is None else 1 + t0_embedding_features

        self.query_network = key_query_network(
            in_features=query_in_features, out_features=in_features
        )
        self.key_network = key_query_network(in_features=num_sources, out_features=in_features)

    def forward(
        self,
        x: dict[str, torch.Tensor],
        t0_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run model forward.

        Returns:
            Output of shape (batch_size, output_sequence_length, in_features).
        """
        batch_size = next(iter(x.values())).shape[0]

        query_in = self.horizon_positions.expand(batch_size, -1, -1)
        if t0_embedding is not None:
            # Each horizon position gets the same t0 embedding. Shape: batch_size,
            # output_sequence_length, 1 + t0_embedding_features
            t0_embedding = t0_embedding.unsqueeze(1).expand(-1, self.output_sequence_length, -1)
            query_in = torch.cat([query_in, t0_embedding], dim=2)

        key_in = self.token_positions.expand(batch_size, -1, -1)

        # The key and query networks take 2D inputs, so flatten the batch and token dimensions
        query = self.query_network(query_in.flatten(0, 1)).reshape(*query_in.shape[:2], -1)
        key = self.key_network(key_in.flatten(0, 1)).reshape(*key_in.shape[:2], -1)

        value = torch.cat([x[k] for k in self.num_tokens_per_source], dim=1)

        return self.cross_attention_layer(query=query, key=key, value=value)
