## Multimodal model architecture

These are fusion models that predict the power output of a location from NWP, non-HRV satellite,
generation history, solar position, datetime features and location ID.

The core model is `late_fusion.LateFusionModel`, shown below.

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

    %% Encoders. Dashed lines are the optional location channel.
    sat --> sat_enc["Spatiotemporal encoder"]
    location_id -.-> sat_enc
    location_id --> loc_emb["Location embedding"]
    location_id -.-> nwp_enc
    nwp --> nwp_enc["Spatiotemporal encoder<br/>(one per source)"]
    gen --> gen_enc["Time series encoder"]
    solar --> solar_enc["Time series encoder"]
    datetime --> dt_enc["Time series encoder"]
    t0_emb["t0 embedding"]

    %% Fusion and output. The &nbsp; lines make the concat box taller so the
    %% seven incoming arrows have room to spread out.
    sat_enc & loc_emb & nwp_enc & gen_enc & solar_enc & dt_enc & t0_emb --> concat["&nbsp;<br/>&nbsp;<br/>Concatenate<br/>1D features<br/>&nbsp;<br/>&nbsp;<br/>&nbsp;"]
    concat --> out_net["Output network"]
    out_net --> forecast["Forecast<br/>(time, quantile)"]
```

Every input is optional. The dashed lines show the optional location channel, which appends an
embedding of the location ID to the satellite and NWP inputs as an extra channel.

- **Spatiotemporal encoders** (`spatiotemporal_encoders`) turn the 4D (time, channel, x, y) NWP
  and satellite inputs into 1D feature vectors.
- **Time series encoders** (`time_series_encoders`) do the same for generation history, solar
  position and datetime features.
- **Output networks** (`output_networks`) are the choices of fusion head.