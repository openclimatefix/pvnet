## Multimodal model architecture

These are fusion models which predict the power output of a location based on NWP, non-HRV satellite, generation history, solar position, datetime features, and location ID.

The core model is `late_fusion.LateFusionModel`, and its architecture is shown in the diagram below.

![multimodal_model_diagram](https://github.com/openclimatefix/PVNet/assets/41546094/118393fa-52ec-4bfe-a0a3-268c94c25f1e)

This model uses encoders which take 4D (time, channel, x, y) inputs of NWP and satellite and encode them into 1D feature vectors. Different encoders are contained inside `spatiotemporal_encoders`. Encoders for the time series inputs are contained inside `time_series_encoders`.

Different choices for the fusion model are contained inside `output_networks`.
