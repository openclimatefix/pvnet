## Temporal attention model architecture

This is a fusion model that predicts the power output of a location from NWP, non-HRV satellite,
generation history, solar position, datetime features and location ID. Unlike the late fusion
model, it keeps the time dimension of each input and uses attention to map it onto the forecast
horizons.

The core model is `temporal_attention.TemporalAttentionModel`, shown below.

```mermaid
---
config:
  layout: elk
  flowchart:
    curve: step
---
flowchart LR
    %% Inputs, in top-to-bottom display order
    sat["Satellite<br/>(time, channel, x, y)"]
    location_id["Location ID"]
    nwp["NWP, per source<br/>(time, channel, x, y)"]
    gen["Generation history"]
    solar["Solar azimuth and elevation"]
    datetime["Date and time (sin/cos)"]
    t0_emb["t0 embedding"]

    %% Encoders. Dashed lines are the optional location channel.
    sat --> sat_enc["Spatiotemporal encoder"]
    location_id -.-> sat_enc
    location_id --> loc_emb["Location embedding"]
    location_id -.-> nwp_enc
    nwp --> nwp_enc["Spatiotemporal encoder<br/>(one per source)"]
    gen --> gen_enc["Time series encoder"]
    solar --> solar_enc["Time series encoder"]
    datetime --> dt_enc["Time series encoder"]

    %% Attention onto the forecast horizons
    sat_enc & nwp_enc & gen_enc & solar_enc & dt_enc --> attention["Attention network<br/>(tokens to horizons)"]
    t0_emb --> attention

    %% Output, applied to each horizon
    attention & loc_emb --> concat["Concatenate<br/>per horizon"]
    concat --> out_net["Output network<br/>(shared across horizons)"]
    out_net --> forecast["Forecast<br/>(time, quantile)"]
```

Every input is optional, but at least one encoder is required. The dashed lines show the optional
location channel, which appends an embedding of the location ID to the satellite and NWP inputs as
an extra channel.

- **Spatiotemporal encoders** (`spatiotemporal_encoders`) turn the 4D (time, channel, x, y) NWP
  and satellite inputs into a sequence of tokens over time.
- **Time series encoders** (`time_series_encoders`) do the same for generation history, solar
  position and datetime features, by splitting each series into patches.
- **Attention networks** (`attention_networks`) map the tokens from all sources onto one feature
  vector for each forecast horizon. In `PositionalCrossAttentionNetwork`, the attention weights
  depend on the positions of the horizons and tokens, and on the t0 embedding, but not on the
  input data.
- **Output networks** are shared with the late fusion model (`late_fusion.output_networks`), and
  make the forecast for each horizon from that horizon's features.
