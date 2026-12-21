from types import FunctionType
from torch import nn, Tensor

from .configs import BaseLossConfig
from .loss_helpers import WEIGHT_DEFAULT_METHOD, REDUCTION_DEFAULT_METHOD
import torch
import inspect
from ..core.constants import LossWeightTypes, LossReductionTypes
import torch.nn.functional as F
from ..utils.utils import config_to_kwargs
from ..utils.annotations import CallableTypes, FunctionAndPartial
from functools import partial

class LossWrapper(nn.Module):

    invalid_batch_seen: Tensor
    # Scalar, nonpersistent bool buffer. In unchecked mode, latches True if
    # any training batch has a zero native mean divisor despite scored samples,
    # or produces a non-finite training loss. Reset at each epoch start and
    # inspect at epoch end; it does not identify which batch failed.

    unscored_batch_seen: Tensor
    # Scalar, nonpersistent bool buffer. In unchecked mode, latches True if
    # any batch has zero weight samples but may still reach optimiser.step().
    # Reset at each epoch start and inspect at epoch end to issue a warning.

    total_weighted_loss: Tensor
    total_batch_weights: Tensor

    def __init__(
            self, loss_func: CallableTypes, loss_config: BaseLossConfig | dict | None = None, reduction_func: LossReductionTypes | nn.Module | FunctionType | None = None,
            weight_func: LossWeightTypes | CallableTypes | None = None, batch_checks: bool = False,
            device: torch.device | str | None = None, **kwargs
    ):
        """
        :param loss_func:
        :param reduction_func: define your own reduction function if you are using a custom loss function. The provided
            reduction_functions are mainly for example, if you use torch build in loss function,
            set it to None is recommended and provide your weight function instead to combine the batch losses according to their weights.
            It should inherit BaseReduction if it is a custom nn.Module object.
        :param weight_func: when you don't use a custom reduction_func, you should provide weight_func.
            It takes predictions, targets to calculate the weight of a batch loss and a sample-wise validation
            indicator of the weight calculation. It should inherit BaseWeight if it is a custom nn.Module class
        :param batch_checks: If check the loss validity every batch, it impacts the efficiency (requires CPU GPU sync)
        """
        super().__init__()
        self.validate_inputs(loss_func, reduction_func, weight_func)
        if reduction_func is not None:
            if type(reduction_func) is LossReductionTypes:
                reduction = REDUCTION_DEFAULT_METHOD[reduction_func]
                self.reduction_func = reduction() if isinstance(reduction, type) and issubclass(reduction, nn.Module) else reduction
            else:
                self.reduction_func = reduction_func
            if weight_func is not None:
                print(f"The weight_func {str(weight_func)} will be ignored as reduction_func has been set and will be used sorely!")
            self.weight_func = None
        else:
            self.reduction_func = None
            if not callable(weight_func): # here, weight_func is not None after validate_inputs, it must be a LossWeightTypes
                weight = WEIGHT_DEFAULT_METHOD[weight_func]
                self.weight_func = weight() if isinstance(weight, type) and issubclass(weight, nn.Module) else weight
            else:
                self.weight_func = weight_func
        self.loss_kwargs = config_to_kwargs(loss_config)
        self.batch_checks = batch_checks
        self.loss_func = loss_func
        self.kwargs = kwargs
        if self.reduction_func is not None:
            self.loss_kwargs.pop("reduction", None)
            if isinstance(loss_func, nn.Module): # it must have reduction attribute after validate_inputs
                self.loss_func.reduction = "none" # Make sure the default reduction function won't apply as we want to use custom reduction function.
        self.register_buffer("invalid_batch_seen", torch.tensor(False), persistent=False)
        self.register_buffer("unscored_batch_seen", torch.tensor(False), persistent=False)
        self.register_buffer("total_weighted_loss", torch.tensor(0.0), persistent=False)
        self.register_buffer("total_batch_weights", torch.tensor(0.0), persistent=False)
        self.accepted_loss_kwargs = self.get_accepted_kwargs(loss_func)

        if device is not None:
            self.to(device) # move loss_func(if is nn.Module), invalid_batch_seen and unscored_batch_seen to the device
        if self.reduction_func is None:
            assert callable(self.weight_func), 'self.weight_func should be callable after initialisation'

    @staticmethod
    def get_accepted_kwargs(loss_func: CallableTypes) -> set[str] | None:
        """
          The keyword names loss_func accepts, or None when it takes **kwargs (accept everything).
          nn.Module instances are inspected through forward() because __call__ is wrapped as (*args, **kwargs).
          The names already consumed by the positional predictions/targets are excluded.
          """
        target = loss_func.forward if isinstance(loss_func, nn.Module) else loss_func
        try:
            parameters = inspect.signature(target).parameters.values()
        except (TypeError, ValueError): # e.g. partial(torch.mul): a builtin with no signature, so pass everything
            return None
        accepted = set()
        positional = []
        for param in parameters:
            if param.kind is inspect.Parameter.VAR_KEYWORD:
                return None
            if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                accepted.add(param.name)
            if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                positional.append(param.name)
        for name in positional[:2]: # already consumed by the positional predictions/targets
            accepted.discard(name)
        return accepted

    @staticmethod
    def validate_inputs(loss_func, reduction_func, weight_func):
        if not isinstance(loss_func, CallableTypes):
            raise TypeError("loss_func must be an nn.Module instance or Python function.")
        if reduction_func is not None:
            # functools.partial reports __module__ 'functools', so unwrapping is needed before the module check.
            origin_func = loss_func.func if isinstance(loss_func, partial) else loss_func
            if isinstance(loss_func, FunctionAndPartial) and getattr(origin_func, "__module__", None) == F.__name__:
                reduction = inspect.signature(loss_func).parameters.get("reduction")
                if reduction is not None and reduction.default != "none":
                    raise ValueError(
                        "Functional loss must use reduction='none' when reduction_func is specified."
                    )
            if type(reduction_func) is LossReductionTypes:
                if reduction_func not in REDUCTION_DEFAULT_METHOD.keys():
                    raise ValueError(f"Unsupported training reduction: {reduction_func}")
            else:
                if not isinstance(reduction_func, CallableTypes):
                    raise TypeError("reduction_func must be an nn.Module instance or a Python function.")
        else:
            if weight_func is None:
                raise ValueError("reduction_func and weight_func cannot both be None!")
            if isinstance(weight_func, LossWeightTypes):
                if weight_func not in WEIGHT_DEFAULT_METHOD.keys():
                    raise ValueError(f"Unsupported weight function: {weight_func}")
                if (weight_func == LossWeightTypes.BASIC_MEAN and isinstance(loss_func, nn.Module) and hasattr(loss_func, "reduction") and loss_func.reduction != "mean"):
                    raise ValueError("'basic_mean' requires a loss whose reduction is 'mean'.")
            else:
                if not isinstance(weight_func, CallableTypes):
                    raise TypeError("weight_func must be an nn.Module instance or a Python function.")
        if reduction_func is not None and isinstance(loss_func, nn.Module):
            if not hasattr(loss_func, "reduction"):
                raise TypeError("The loss module must support reduction='none'.")

    def reset_indicators(self):
        self.invalid_batch_seen.zero_()
        self.unscored_batch_seen.zero_()
        self.total_weighted_loss.zero_()
        self.total_batch_weights.zero_()

    def forward(
            self, predictions: Tensor | dict, targets: Tensor | dict, *,
            training: bool, batch_idx: int, **common_kwargs
    ) -> tuple[Tensor, Tensor, Tensor]:
        loss_kwargs = {**self.loss_kwargs, **(common_kwargs or {})}
        if self.accepted_loss_kwargs is not None:
            loss_kwargs = {k: v for k, v in loss_kwargs.items() if k in self.accepted_loss_kwargs}
        helper_kwargs = {**self.kwargs, **(common_kwargs or {})}
        if self.reduction_func is not None:
            raw_loss = self.loss_func(predictions, targets, **loss_kwargs) # run without reduction as self.loss_func.reduction = "none"
            if isinstance(predictions, Tensor) and isinstance(targets, Tensor) and isinstance(raw_loss, Tensor) and raw_loss.numel() > max(predictions.numel(), targets.numel()):
                raise ValueError(
                    f"Element-wise loss has {raw_loss.numel()} values for predictions {tuple(predictions.shape)} and "
                    f"targets {tuple(targets.shape)}: torch broadcast them instead of pairing samples. "
                    "Reshape the targets (targets.reshape(predictions.shape)) or drop the trailing prediction axis."
                )
            loss, unit_loss, denominator, bad_divisor = self.reduction_func(raw_loss, targets, predictions=predictions, **helper_kwargs)
        else:
            loss = self.loss_func(predictions, targets, **loss_kwargs) # run with reduction
            if isinstance(loss, Tensor) and loss.numel() != 1:
                raise ValueError(
                    f"weight_func path expects a reduced (scalar) loss, but {type(self.loss_func).__name__} returned "
                    f"{tuple(loss.shape)}. Provide reduction='mean' to the loss, or use reduction_func instead."
                )
            unit_loss, denominator, bad_divisor = self.weight_func(loss, predictions, targets, **helper_kwargs)
        if training:
            self.unscored_batch_seen.logical_or_(denominator == 0)
            self.invalid_batch_seen.logical_or_(bad_divisor | ~torch.isfinite(loss))
            if self.batch_checks:
                status = torch.where(
                    bad_divisor, 2,
                    torch.where(
                        denominator == 0, 1,
                        torch.where(~torch.isfinite(loss), 3, 0),
                        ),
                )
                code = int(status.item())
                if code == 1:
                    raise ValueError("Batch loss has zero total target weight.")
                if code == 2:
                    raise ValueError("Batch loss has invalid target weight.")
                if code == 3:
                    raise ValueError("Training loss is non-finite.")
        with torch.no_grad():
            batch_numerator = unit_loss.detach() * denominator.detach()
            self.total_weighted_loss.add_(batch_numerator)
            self.total_batch_weights.add_(denominator.detach())
        return loss, batch_numerator, denominator

    def aggregate_epoch(self) -> Tensor:
        denominator = torch.where(
            self.total_batch_weights > 0,
            self.total_batch_weights,
            torch.ones_like(self.total_batch_weights)
        )
        epoch_loss = self.total_weighted_loss / denominator
        return epoch_loss