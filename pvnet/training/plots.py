"""Plots logged during training"""
from collections.abc import Sequence

import matplotlib.pyplot as plt
import pandas as pd
import pylab
import torch
import wandb
from ocf_data_sampler.datasets import TensorBatch


def wandb_line_plot(
    x: Sequence[float], 
    y: Sequence[float], 
    xlabel: str, 
    ylabel: str, 
    title: str | None = None,
    add_identity_line: bool = False,
) -> wandb.plot.CustomChart:
    """Make a wandb line plot"""
    # Main series data
    data = [[xi, yi, "model"] for xi, yi in zip(x, y)]
    
    # Add identity line endpoints if requested
    if add_identity_line:
        min_val, max_val = min(x), max(x)
        data.append([min_val, min_val, "y=x"])
        data.append([max_val, max_val, "y=x"])

    table = wandb.Table(data=data, columns=[xlabel, ylabel, "key"])

    # stroke=None creates a clean single line; stroke="key" creates multi-line legend
    stroke_col = "key" if add_identity_line else None

    return wandb.plot.line(
        table=table, 
        x=xlabel, 
        y=ylabel, 
        stroke=stroke_col, 
        title=title
    )

def plot_sample_forecasts(
    batch: TensorBatch,
    y_hat: torch.Tensor,
    quantiles: list[float] | None,
) -> plt.Figure:
    """Plot a batch of data and the forecast from that batch"""

    y = batch["generation_target"].cpu().numpy()
    y_hat = y_hat.cpu().numpy()
    ids = batch["location_id"]
    times_utc = batch["generation_target_time_utc"].cpu().numpy()
    batch_size = y.shape[0]

    fig, axes = plt.subplots(4, 4, figsize=(16, 16))

    for i, ax in enumerate(axes.ravel()[:batch_size]):

        forecast_times = pd.to_datetime(times_utc[i], unit="s")

        ax.plot(forecast_times, y[i], marker=".", color="k", label=r"$y$")

        if quantiles is None:
            ax.plot(
                forecast_times,
                y_hat[i],
                marker=".",
                color="r",
                label=r"$\hat{y}$",
            )
        else:
            cm = pylab.get_cmap("twilight")
            for nq, q in enumerate(quantiles):
                ax.plot(
                    forecast_times,
                    y_hat[i, :, nq],
                    color=cm(q),
                    label=r"$\hat{y}$" + f"({q})",
                    alpha=0.7,
                )

        ax.set_title(f"ID: {ids[i]} | {forecast_times[0].date()}", fontsize="small")

        xticks = [t for t in forecast_times if t.minute == 0][::2]
        ax.set_xticks(ticks=xticks, labels=[f"{t.hour:02}" for t in xticks], rotation=90)
        ax.grid()

    axes[0, 0].legend(loc="best")

    if batch_size<16:
        for ax in axes.ravel()[batch_size:]:
            ax.axis("off")
    
    for ax in axes[-1, :]:
        ax.set_xlabel("Time (hour of day)")

    title =  "Normed generation output"
    
    plt.suptitle(title)
    plt.tight_layout()

    return fig
