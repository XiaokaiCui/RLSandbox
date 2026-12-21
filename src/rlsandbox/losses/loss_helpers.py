import torch
from torch import nn, Tensor
from ..core.constants import LossWeightTypes, LossReductionTypes


def sum_reduction(raw: Tensor, targets: Tensor, **kwargs) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch_size = targets.shape[0] # typically shape[0] is the batch size
    batch_weight = raw.new_tensor(batch_size, dtype=torch.long)
    loss = raw.sum()
    unit_loss = loss.detach() / batch_weight.clamp_min(1)
    return loss, unit_loss, batch_weight, torch.zeros((), dtype=torch.bool, device=raw.device)

def batchmean_reduction(raw: Tensor, targets: Tensor, **kwargs) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Divide the sum of all unreduced losses by batch size. Useful for KL divergence and custom losses requiring sum/B.
    raw must have a leading batch dimension [B, ...].
    Assuming shape [B, F], B is batch size, F is the prediction size per sample.
    """
    if raw.ndim == 0:
        raise ValueError("batchmean requires an unreduced loss with a batch dimension.")
    batch_weight = raw.new_tensor(raw.shape[0], dtype=torch.long)
    loss = raw.sum() / batch_weight.clamp_min(1)
    unit_loss = loss.detach()
    return loss, unit_loss, batch_weight, torch.zeros((), dtype=torch.bool, device=raw.device)

def mean_reduction(raw: Tensor, targets: Tensor, **kwargs) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch_weight = raw.new_tensor(raw.numel(), dtype=torch.long)
    loss = raw.sum() / batch_weight.clamp_min(1)
    unit_loss = loss.detach()
    return loss, unit_loss, batch_weight, torch.zeros((), dtype=torch.bool, device=raw.device)

class NoParameterModule(nn.Module):
    """Base class for modules without parameters or submodules."""

    def __setattr__(self, name, value):
        if isinstance(value, (nn.Parameter, nn.Module)):
            raise TypeError("Weight functions cannot contain parameters or submodules.")
        super().__setattr__(name, value)

    def register_parameter(self, name, param):
        if param is not None:
            raise TypeError("Weight functions cannot contain parameters.")
        super().register_parameter(name, param)

    def add_module(self, name, module):
        if module is not None:
            raise TypeError("Weight functions cannot contain submodules.")
        super().add_module(name, module)

class BaseWeight(NoParameterModule):

    @torch.no_grad()
    def forward(self, loss: Tensor, predictions: Tensor, targets: Tensor, **kwargs) -> tuple[Tensor, Tensor, Tensor]:
        """
        :return:
            unit_avg_loss: Scalar Tensor, detached average loss per unit of weight. It must detach from loss.
            total_unit_weight: Scalar Tensor, total effective weight of the batch.
            invalid_weight: Scalar bool Tensor, indicates invalid weights or denominator.
        """
        return self.calculate(loss, predictions, targets, **kwargs)

    def calculate(self, loss: Tensor, predictions: Tensor, targets: Tensor, **kwargs) -> tuple[Tensor, Tensor, Tensor]:
        raise NotImplementedError

class BaseReduction(NoParameterModule):

    def forward(self, raw: Tensor, targets: Tensor, **kwargs) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        :return:
            batch_loss: Scalar Tensor, used for backpropagation.
            unit_avg_loss: Scalar Tensor, detached average loss per unit of weight. It must detach from loss.
            total_unit_weight: Scalar Tensor, total effective weight of the batch.
            invalid_weight: Scalar bool Tensor, indicates invalid weights or denominator.
        """
        return self.calculate(raw, targets, **kwargs)

    def calculate(self, raw: Tensor, targets: Tensor, **kwargs) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        raise NotImplementedError

class BasicMeanWeight(BaseWeight):
    def calculate(self, loss: Tensor, predictions: Tensor, targets: Tensor, **kwargs) -> tuple[Tensor, Tensor, Tensor]:
        if predictions.shape != targets.shape:
            raise ValueError("Predictions and targets must have matching shapes when using BasicMeanWeight.")
        unit_loss = loss.detach()
        batch_weight = predictions.new_tensor(targets.numel(), dtype=torch.long)
        bad_divisor = torch.zeros((), dtype=torch.bool, device=predictions.device)
        return unit_loss, batch_weight, bad_divisor


class WeightedMeanReduction(BaseReduction):
    """
    Weighted mean of unreduced losses.
    Weights can be supplied through sample_weights, or extracted
    from targets[..., weights_idx] for backward compatibility.
    Weight dimensions must match the leading dimensions of raw.
    Any remaining dimensions of raw are averaged before weighting.
    For example:
        raw [B]       + weights [B]    -> weighted mean
        raw [B, F]    + weights [B]    -> mean over F, then weighted mean
        raw [B, T, F] + weights [B, T] -> mean over F, then weighted mean
        raw [B, T]    + weights [B, T] -> elementwise weighted mean
    """
    def calculate(self, raw: Tensor, targets: Tensor, **kwargs) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if "sample_weights" in kwargs:
            weights = kwargs["sample_weights"]
        elif "weights_idx" in kwargs:
            weights = targets[..., kwargs["weights_idx"]]
        else:
            raise ValueError("Provide sample_weights or weights_idx.")
        if not isinstance(weights, Tensor) or raw.ndim == 0 or weights.ndim == 0:
            raise ValueError("Weights and raw losses must have batch dimensions.")
        if raw.shape[:weights.ndim] != weights.shape:
            raise ValueError(f"Weights {weights.shape} must match the leading dimensions of raw losses {raw.shape}.")
        if raw.dtype in (torch.float16, torch.bfloat16):
            raw = raw.float()
        weights = weights.to(device=raw.device, dtype=raw.dtype)
        if weights.ndim < raw.ndim:
            raw = raw.mean(dim=tuple(range(weights.ndim, raw.ndim)))
        batch_weight = weights.sum()
        loss = (raw * weights).sum() / batch_weight.clamp_min(1e-12)
        bad_divisor = (~torch.isfinite(weights) | (weights < 0)).any() | ~torch.isfinite(batch_weight)
        return loss, loss.detach(), batch_weight, bad_divisor

REDUCTION_DEFAULT_METHOD = {
    LossReductionTypes.SUM: sum_reduction,
    LossReductionTypes.BATCH_MEAN: batchmean_reduction,
    LossReductionTypes.MEAN: mean_reduction,
    LossReductionTypes.WEIGHTED_MEAN: WeightedMeanReduction
}

WEIGHT_DEFAULT_METHOD = {
    LossWeightTypes.BASIC_MEAN: BasicMeanWeight, # native mean reduction with an element-count denominator
}