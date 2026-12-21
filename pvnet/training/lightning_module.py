"""Pytorch lightning module for training PVNet models"""

import itertools
from typing import Literal

import lightning.pytorch as pl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from ocf_data_sampler.datasets import TensorBatch
from torch.utils.data import default_collate

from pvnet.models.base_model import BaseModel, get_median_prediction
from pvnet.optimizers import AbstractOptimizer
from pvnet.training.plots import (
    plot_sample_forecasts,
    wandb_line_plot,
    wandb_quantile_quantile_plot,
)
from pvnet.training.utils import validate_batch_for_model


def _calculate_quantile_loss(
    y_quantiles: torch.Tensor,
    y: torch.Tensor,
    quantiles: list[float],
) -> torch.Tensor:
    """Calculate quantile loss.

    Args:
        y_quantiles: Quantile prediction of network, with the quantiles in the last dimension
        y: Target values, with the shape of y_quantiles without its last dimension
        quantiles: The quantiles predicted, in the order of the last dimension of y_quantiles

    Returns:
        Quantile loss
    """
    loss = 0
    for i, q in enumerate(quantiles):
        errors = y - y_quantiles[..., i]
        loss += torch.max((q - 1) * errors, q * errors).mean()
    return 2 * loss / len(quantiles)


def _calculate_common_losses(
    y: torch.Tensor,
    y_hat: torch.Tensor,
    quantiles: list[float],
) -> dict[str, torch.Tensor]:
    """Calculate losses common to train, and val

    The MSE and MAE are of the median prediction.
    """
    y_hat_central = get_median_prediction(y_hat, quantiles)
    return {
        "quantile_loss": _calculate_quantile_loss(y_hat, y, quantiles),
        "MSE": F.mse_loss(y_hat_central, y),
        "MAE": F.l1_loss(y_hat_central, y),
    }


def _calculate_fraction_below_quantiles(y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
    """Calculate the fraction of targets below each predicted quantile, to check calibration.

    Targets below 0.01, which are dominated by night, are left out.

    Args:
        y: Target values, with shape [num_samples, forecast_step]
        y_hat: Quantile predictions, with shape [num_samples, forecast_step, num_quantiles]

    Returns:
        The fraction below each quantile, with shape [num_quantiles]
    """
    below = y.unsqueeze(-1) <= y_hat
    return below[y >= 0.01].float().mean(dim=0)


def _calculate_error_extremes(errors: torch.Tensor) -> dict[str, float]:
    """Calculate percentiles in the tails of the errors, and of the absolute errors.

    Args:
        errors: Targets minus the median predictions, of any shape

    Returns:
        The percentiles, keyed by metric name
    """
    errors = errors.numpy()
    error_extremes = np.quantile(errors, [0.02, 0.05, 0.95, 0.98])
    abs_error_extremes = np.quantile(np.abs(errors), [0.95, 0.98])
    return {
        "2nd_percentile_error": error_extremes[0],
        "5th_percentile_error": error_extremes[1],
        "95th_percentile_error": error_extremes[2],
        "98th_percentile_error": error_extremes[3],
        "95th_percentile_absolute_error": abs_error_extremes[0],
        "98th_percentile_absolute_error": abs_error_extremes[1],
    }


class PVNetLightningModule(pl.LightningModule):
    """Lightning module for training PVNet models"""

    def __init__(
        self,
        model: BaseModel,
        optimizer: AbstractOptimizer,
        compile_mode: Literal["default", "reduce-overhead"] | None = None,
    ):
        """Lightning module for training PVNet models

        Args:
            model: The PVNet model
            optimizer: Optimizer
            compile_mode: If set, compile the model in place with torch.compile in this mode. The
                model is compiled when it is first run, at the start of training. "reduce-overhead"
                is recommended. None disables compilation.
        """
        super().__init__()

        self.model = model
        self._optimizer = optimizer

        if compile_mode is not None:
            self.model.compile(mode=compile_mode)

        # Running totals of the training metrics over the epoch. These are reset in
        # on_train_epoch_start, but are also set here since Lightning skips that hook when resuming
        # from a checkpoint saved partway through an epoch
        self._train_epoch_sums: dict[str, torch.Tensor] = {}
        self._train_epoch_steps: int = 0

        # Model must have lr to allow tuning
        # This setting is only used when lr is tuned with callback
        self.lr = None

    def configure_optimizers(self):
        """Configure the optimizers using learning rate found with LR finder if used"""
        if self.lr is not None:
            # Use learning rate found by learning rate finder callback
            self._optimizer.lr = self.lr
        return self._optimizer(self.model)

    def on_train_epoch_start(self) -> None:
        """Run at start of training epoch"""
        self._train_epoch_sums = {}
        self._train_epoch_steps = 0

    def training_step(self, batch: TensorBatch, batch_idx: int) -> torch.Tensor:
        """Run training step"""
        y_hat = self.model(batch)

        y = batch["generation_target"]

        losses = _calculate_common_losses(y, y_hat, self.model.output_quantiles)

        # Logging has a significant overhead each step. So the metrics are accumulated each step
        # and their epoch means are logged at the end of the epoch, and the step metrics are only
        # logged on the steps which are sent to the logger. Lightning sends a step's metrics when
        # global_step + 1 is a multiple of log_every_n_steps, and setting it to 0 disables step
        # logging
        for k, v in losses.items():
            self._train_epoch_sums[k] = self._train_epoch_sums.get(k, 0) + v.detach()
        self._train_epoch_steps += 1

        log_every_n_steps = self.trainer.log_every_n_steps
        if log_every_n_steps > 0 and (self.global_step + 1) % log_every_n_steps == 0:
            self.log_dict(
                {f"{k}/train_step": v for k, v in losses.items()}, on_step=True, on_epoch=False
            )

        return losses["quantile_loss"]

    def on_train_epoch_end(self) -> None:
        """Log the means of the training metrics over the epoch"""
        self.log_dict(
            {
                f"{k}/train_epoch": v / self._train_epoch_steps
                for k, v in self._train_epoch_sums.items()
            },
            on_step=False,
            on_epoch=True,
        )

    def on_validation_epoch_start(self):
        """Run at start of val period"""
        # Set up stores for predictions and targets so all metrics can be computed in bulk at the
        # end of the validation loop
        self._val_y: list[torch.Tensor] = []
        self._val_y_hat: list[torch.Tensor] = []

        val_dataset = self.trainer.val_dataloaders.dataset

        # Check once, before training and before any forward pass, including the example plots
        # below, that the batches have the inputs the model expects
        if self.trainer.sanity_checking:
            validate_batch_for_model(batch=default_collate([val_dataset[0]]), model=self.model)

        # Log some example forecasts to wandb
        if isinstance(self.logger, pl.loggers.WandbLogger):
            plots_per_figure = 16
            num_figures = 2

            # The first samples, split into figures, with fewer figures if the dataset is small
            sample_idxs = range(min(plots_per_figure * num_figures, len(val_dataset)))
            images = {}
            for plot_num, idxs in enumerate(itertools.batched(sample_idxs, plots_per_figure)):
                batch = self.transfer_batch_to_device(
                    batch=default_collate([val_dataset[i] for i in idxs]),
                    device=self.device,
                    dataloader_idx=0,
                )

                fig = plot_sample_forecasts(
                    batch=batch,
                    y_hat=self.model(batch),
                    quantiles=self.model.output_quantiles,
                )

                images[f"val_forecast_samples/sample_set_{plot_num}"] = wandb.Image(fig)

                plt.close(fig)

            self.logger.experiment.log(images, step=self.trainer.global_step)

    def validation_step(self, batch: TensorBatch, batch_idx: int) -> None:
        """Run validation step

        The targets and predictions are stored on the CPU, and the validation metrics are
        calculated from them all at the end of the epoch, since logging metrics on each step has
        a large overhead.
        """
        y_hat = self.model(batch)

        self._val_y.append(batch["generation_target"].cpu())
        self._val_y_hat.append(y_hat.cpu())

    def on_validation_epoch_end(self) -> None:
        """Calculate and log the validation metrics over the whole epoch"""

        # Concatenate all the validation predictions and targets and then reset
        val_y = torch.cat(self._val_y)  # Shape: [num_samples, forecast_step]
        val_y_hat = torch.cat(self._val_y_hat)  # Shape: [num_samples, forecast_step, num_quantiles]

        self._val_y = []
        self._val_y_hat = []

        metrics = _calculate_common_losses(val_y, val_y_hat, self.model.output_quantiles)
        metrics = {f"{k}/val": v for k, v in metrics.items()}

        val_quantiles = _calculate_fraction_below_quantiles(val_y, val_y_hat)
        metrics.update(
            {
                f"val_fraction_below/fraction_below_{q:.2f}_quantile": frac
                for q, frac in zip(self.model.output_quantiles, val_quantiles)
            }
        )

        val_errors = val_y - get_median_prediction(val_y_hat, self.model.output_quantiles)

        val_horizon_maes = val_errors.abs().mean(dim=0)
        val_horizon_mses = (val_errors**2).mean(dim=0)
        metrics.update({f"val_step_MAE/step_{i:03}": m for i, m in enumerate(val_horizon_maes)})
        metrics.update({f"val_step_MSE/step_{i:03}": m for i, m in enumerate(val_horizon_mses)})

        error_extremes = _calculate_error_extremes(val_errors)
        metrics.update({f"error_extremes/{k}": v for k, v in error_extremes.items()})

        self.log_dict(metrics, on_step=False, on_epoch=True)

        if isinstance(self.logger, pl.loggers.WandbLogger):
            horizon_mae_plot = wandb_line_plot(
                x=np.arange(self.model.output_sequence_length),
                y=val_horizon_maes.numpy(),
                xlabel="Horizon step",
                ylabel="MAE",
                title="Val horizon loss curve",
            )

            qq_plot = wandb_quantile_quantile_plot(
                self.model.output_quantiles,
                val_quantiles.tolist(),
            )

            self.logger.experiment.log(
                {
                    "val_horizon_mae_plot": horizon_mae_plot,
                    "quantile_quantile": qq_plot,
                },
                step=self.trainer.global_step,
            )
