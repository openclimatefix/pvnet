"""Pytorch lightning module for training PVNet models"""

import lightning.pytorch as pl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from ocf_data_sampler.datasets import TensorBatch
from torch.utils.data import default_collate

from pvnet.models.base_model import BaseModel
from pvnet.optimizers import AbstractOptimizer
from pvnet.training.plots import (
    plot_sample_forecasts,
    wandb_line_plot,
    wandb_quantile_quantile_plot,
)
from pvnet.training.utils import validate_batch_for_model


class PVNetLightningModule(pl.LightningModule):
    """Lightning module for training PVNet models"""

    def __init__(
        self,
        model: BaseModel,
        optimizer: AbstractOptimizer,
    ):
        """Lightning module for training PVNet models

        Args:
            model: The PVNet model
            optimizer: Optimizer
        """
        super().__init__()

        self.model = model
        self._optimizer = optimizer

        # Model must have lr to allow tuning
        # This setting is only used when lr is tuned with callback
        self.lr = None

    def _calculate_quantile_loss(self, y_quantiles: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Calculate quantile loss.

        Note:
            Implementation copied from:
                https://pytorch-forecasting.readthedocs.io/en/stable/_modules/pytorch_forecasting
                /metrics/quantile.html#QuantileLoss.loss

        Args:
            y_quantiles: Quantile prediction of network
            y: Target values

        Returns:
            Quantile loss
        """
        losses = []
        for i, q in enumerate(self.model.output_quantiles):
            errors = y - y_quantiles[..., i]
            losses.append(torch.max((q - 1) * errors, q * errors).unsqueeze(-1))
        losses = 2 * torch.cat(losses, dim=2)

        return losses.mean()

    def configure_optimizers(self):
        """Configure the optimizers using learning rate found with LR finder if used"""
        if self.lr is not None:
            # Use learning rate found by learning rate finder callback
            self._optimizer.lr = self.lr
        return self._optimizer(self.model)

    def _calculate_common_losses(
        self,
        y: torch.Tensor,
        y_hat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Calculate losses common to train, and val"""

        losses = {}

        losses["quantile_loss"] = self._calculate_quantile_loss(y_hat, y)
        y_hat = self.model._quantiles_to_prediction(y_hat)

        losses.update({"MSE": F.mse_loss(y_hat, y), "MAE": F.l1_loss(y_hat, y)})

        return losses

    def training_step(self, batch: TensorBatch, batch_idx: int) -> torch.Tensor:
        """Run training step"""
        y_hat = self.model(batch)

        y = batch["generation_target"]

        losses = self._calculate_common_losses(y, y_hat)
        losses = {f"{k}/train": v for k, v in losses.items()}

        self.log_dict(losses, on_step=True, on_epoch=True, batch_size=y.size(0))

        return losses["quantile_loss/train"]

    def _calculate_val_losses(
        self,
        y: torch.Tensor,
        y_hat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Calculate additional losses only run in validation"""

        losses = {}

        metric_name = "val_fraction_below/fraction_below_{:.2f}_quantile"
        # Add fraction below each quantile for calibration
        val_quantiles = np.zeros(len(self.model.output_quantiles))
        for i, quantile in enumerate(self.model.output_quantiles):
            below_quant = y <= y_hat[..., i]
            # Mask values small values, which are dominated by night
            mask = y >= 0.01
            below_quant_masked_mean = below_quant[mask].float().mean()
            losses[metric_name.format(quantile)] = below_quant_masked_mean
            val_quantiles[i] = below_quant_masked_mean
        self._val_quantiles.append(val_quantiles)

        return losses

    def _calculate_step_metrics(
        self,
        y: torch.Tensor,
        y_hat: torch.Tensor,
    ) -> tuple[np.array, np.array]:
        """Calculate the MAE and MSE at each forecast step"""

        mae_each_step = torch.mean(torch.abs(y_hat - y), dim=0).cpu().numpy()
        mse_each_step = torch.mean((y_hat - y) ** 2, dim=0).cpu().numpy()

        return mae_each_step, mse_each_step

    def _store_val_predictions(self, batch: TensorBatch, y_hat: torch.Tensor) -> None:
        """Internally store the validation targets and predictions"""
        # Shape: [batch_size, forecast_step]
        self._val_y.append(batch["generation_target"].cpu().numpy())
        # Shape: [batch_size, forecast_step, num_quantiles]
        self._val_y_hat.append(y_hat.cpu().numpy())

    def on_validation_epoch_start(self):
        """Run at start of val period"""
        # Set up stores which we will fill during validation
        self._val_y: list[np.ndarray] = []
        self._val_y_hat: list[np.ndarray] = []
        self._val_horizon_maes: list[np.array] = []
        self._val_quantiles: list[np.array] = []

        # Plot some sample forecasts
        val_dataset = self.trainer.val_dataloaders.dataset

        plots_per_figure = 16
        num_figures = 2

        for plot_num in range(num_figures):
            idxs = np.arange(plots_per_figure) + plot_num * plots_per_figure
            idxs = idxs[idxs < len(val_dataset)]

            if len(idxs) == 0:
                continue

            batch = default_collate([val_dataset[i] for i in idxs])
            batch = self.transfer_batch_to_device(batch, self.device, dataloader_idx=0)

            # Batch validation check only during sanity check phase - use first batch
            if self.trainer.sanity_checking and plot_num == 0:
                validate_batch_for_model(batch=batch, model=self.model)

            # Save example forecast plots via logger
            if self.logger:
                y_hat = self.model(batch)

                fig = plot_sample_forecasts(
                    batch,
                    y_hat,
                    quantiles=self.model.output_quantiles,
                )

                plot_name = f"val_forecast_samples/sample_set_{plot_num}"

                self.logger.experiment.log(
                    {plot_name: wandb.Image(fig)},
                    step=self.trainer.global_step,
                )

                plt.close(fig)

    def validation_step(self, batch: TensorBatch, batch_idx: int) -> None:
        """Run validation step"""

        y_hat = self.model(batch)

        # Internally store the val predictions
        self._store_val_predictions(batch, y_hat)

        y = batch["generation_target"]

        losses = self._calculate_common_losses(y, y_hat)
        losses = {f"{k}/val": v for k, v in losses.items()}

        losses.update(self._calculate_val_losses(y, y_hat))

        # Calculate the horizon MAE/MSE metrics
        y_hat_mid = self.model._quantiles_to_prediction(y_hat)

        mae_step, mse_step = self._calculate_step_metrics(y, y_hat_mid)

        # Store to make horizon-MAE plot
        self._val_horizon_maes.append(mae_step)

        # Also add each step to logged metrics
        losses.update({f"val_step_MAE/step_{i:03}": m for i, m in enumerate(mae_step)})
        losses.update({f"val_step_MSE/step_{i:03}": m for i, m in enumerate(mse_step)})

        # Log the metrics
        self.log_dict(losses, on_step=False, on_epoch=True, batch_size=y.size(0))

    def on_validation_epoch_end(self) -> None:
        """Run on epoch end"""

        val_y = np.concatenate(self._val_y)
        val_y_hat = np.concatenate(self._val_y_hat)
        self._val_y = []
        self._val_y_hat = []

        val_horizon_maes = np.mean(self._val_horizon_maes, axis=0)
        self._val_horizon_maes = []

        if isinstance(self.logger, pl.loggers.WandbLogger):
            # Calculate and log extreme error metrics
            val_error = val_y - self.model._quantiles_to_prediction(val_y_hat)

            # Factor out this part of the string for brevity below
            s = "error_extremes/{}_percentile_median_forecast_error"
            s_abs = "error_extremes/{}_percentile_median_forecast_absolute_error"

            error_extremes = np.quantile(val_error, [0.02, 0.05, 0.95, 0.98])
            abs_error_extremes = np.quantile(np.abs(val_error), [0.95, 0.98])

            extreme_error_metrics = {
                s.format("2nd"): error_extremes[0],
                s.format("5th"): error_extremes[1],
                s.format("95th"): error_extremes[2],
                s.format("98th"): error_extremes[3],
                s_abs.format("95th"): abs_error_extremes[0],
                s_abs.format("98th"): abs_error_extremes[1],
            }

            self.log_dict(extreme_error_metrics, on_step=False, on_epoch=True)

            # Create the horizon accuracy curve
            horizon_mae_plot = wandb_line_plot(
                x=np.arange(self.model.output_sequence_length),
                y=val_horizon_maes,
                xlabel="Horizon step",
                ylabel="MAE",
                title="Val horizon loss curve",
            )

            wandb.log(
                {"val_horizon_mae_plot": horizon_mae_plot},
                step=self.trainer.global_step,                
            )

            # Create a quantile-quantile plot
            val_quantiles = np.mean(self._val_quantiles, axis=0)
            self._val_quantiles = []

            qq_plot = wandb_quantile_quantile_plot(self.model.output_quantiles, val_quantiles)

            wandb.log(
                {"quantile_quantile": qq_plot},
                step=self.trainer.global_step,
            )
