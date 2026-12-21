import torch
from torch.utils.tensorboard import SummaryWriter
from .configs import MonitorConfig
from .constants import TrainingPlot, PlotTypes
from torch import Tensor
from typing import Any
from ..utils.utils import resolve_runtime_object
from ..utils.annotations import CallableTypes, TensorOrDict
from torch import nn

class TrainingMonitor:
    def __init__(self, model: torch.nn.Module, optimiser: torch.optim.Optimizer, device: str, config: MonitorConfig, feature_extractor: nn.Module | None = None):
        if config.scalar_frequency <= 0 or config.histogram_frequency <= 0 or config.mixed_frequency <= 0:
            raise ValueError(f"Logging frequencies must be positive. But got {config.scalar_frequency} and {config.histogram_frequency} and {config.mixed_frequency}")
        self.model, self.optimiser, self.feature_extractor = model, optimiser, feature_extractor
        self.writer = SummaryWriter(str(config.monitor_directory))
        self.plots = config.plots
        self.device = torch.device(device)
        self.window_loss = torch.zeros((), device=self.device)
        self.window_count = 0
        self.training_callbacks = {(cb[0], PlotTypes(cb[1])): resolve_runtime_object(name=cb[2]) for cb in config.training_callbacks} if config.training_callbacks else dict()
        self.eval_callbacks = {(cb[0], PlotTypes(cb[1])): resolve_runtime_object(name=cb[2]) for cb in config.eval_callbacks} if config.eval_callbacks else dict()
        self.scalar_frequency = config.scalar_frequency
        self.histogram_frequency = config.histogram_frequency
        self.snapshot_frequency = config.histogram_frequency
        self.mixed_frequency = config.mixed_frequency
        self.total_predictions = None
        self.total_targets = None

    def named_parameters(self):
        seen = set()
        for prefix, module in (
                ("model", self.model),
                ("feature_extractor", self.feature_extractor)
        ):
            if module is None:
                continue
            for name, p in module.named_parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    yield f"{prefix}.{name}", p

    @torch.no_grad()
    def snapshot(self, step: int) -> dict[str, Tensor] | None:
        update_plots = {
            TrainingPlot.UPDATE_NORM,
            TrainingPlot.RELATIVE_UPDATE,
            TrainingPlot.UPDATE_HISTOGRAM,
        }
        # Copy weights only when updates will be recorded, otherwise None
        if step % self.snapshot_frequency or not (self.plots & update_plots):
            return None
        return {
            name: p.detach().clone()
            for name, p in self.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def log_evaluation(self, step: int, loss: float, metrics: dict[tuple[str, PlotTypes], float | int | Tensor] | None = None):
        self._log_evaluation_loss(loss, step)
        self._log_metrics(step, metrics, tag_suffix="/eval")

    @torch.no_grad()
    def log_training(self, step: int, batch_numerator: int | float, batch_denominator: int | float, snapshot: dict[str, Tensor] | None, metrics: dict[tuple[str, PlotTypes], float | int | Tensor] | None = None):
        # this function log the training step from step to step + 1 with parameters recorded at step + 1
        self.window_loss +=  batch_numerator
        self.window_count += batch_denominator
        if self._record_scalar(step) and self.window_count > 0:
            self._log_training_loss((self.window_loss / self.window_count).item(), step + 1)
            self._reset_window()
            self._log_learning_rate(step + 1)
        if self._record_histogram(step):
            for name, p in self.named_parameters():
                self._log_parameters(name, p, step + 1)
                self._log_gradients(name, p, step + 1)
                if snapshot is not None and name in snapshot:
                    self._log_updates(snapshot, name, p, step + 1)
        self._log_metrics(step + 1, metrics)

    def _record_scalar(self, step: int):
        return step % self.scalar_frequency == 0

    def _record_histogram(self, step: int):
        return step % self.histogram_frequency == 0

    def _record_mixed(self, step: int):
        return step % self.mixed_frequency == 0

    def get_valid_metric_types(self, step: int, ignore_case: PlotTypes | None =PlotTypes.MIXED_PLOTS):
        valid_metric_types = {
            PlotTypes.ADD_SCALAR if self._record_scalar(step) else None,
            PlotTypes.ADD_HISTOGRAM if self._record_histogram(step) else None,
            PlotTypes.MIXED_PLOTS if self._record_mixed(step) else None,
        }
        return {i for i in valid_metric_types if i is not None and i is not ignore_case}

    def _reset_window(self):
        self.window_loss.zero_()
        self.window_count = 0

    def _log_evaluation_loss(self, loss: float, step: int):
        if TrainingPlot.EVAL_LOSS in self.plots:
            self.writer.add_scalar(TrainingPlot.EVAL_LOSS.value, loss, step)

    def _log_training_loss(self, loss: float, step: int):
        if TrainingPlot.TRAINING_LOSS in self.plots:
            self.writer.add_scalar(TrainingPlot.TRAINING_LOSS.value, loss, step)

    def _log_metrics(self, step: int, metrics: dict[tuple[str, PlotTypes], float | int | Tensor] | None = None, tag_suffix: str = ""):
        if metrics is not None:
            for k, v in metrics.items():
                if k[1] == PlotTypes.ADD_SCALAR:
                    self.writer.add_scalar(k[0] + tag_suffix, v, step)
                if k[1] == PlotTypes.ADD_HISTOGRAM:
                    if not isinstance(v, Tensor):
                        raise TypeError(f"Histogram metric requires a Tensor, but got {type(v)}")
                    self.writer.add_histogram(k[0] + tag_suffix, v, step)

    def _log_learning_rate(self, step: int):
        if TrainingPlot.LEARNING_RATE in self.plots:
            for i, group in enumerate(self.optimiser.param_groups):
                self.writer.add_scalar(
                    f"{TrainingPlot.LEARNING_RATE.value}/group_{i}",
                    group["lr"], step
                )

    def _log_parameters(self, name: str, p: torch.Tensor, step: int):
        if TrainingPlot.PARAMETER_NORM in self.plots:
            self.writer.add_scalar(f"{TrainingPlot.PARAMETER_NORM.value}/{name}", p.norm().item(), step)
        if TrainingPlot.PARAMETER_HISTOGRAM in self.plots:
            self.writer.add_histogram(
                f"{TrainingPlot.PARAMETER_HISTOGRAM.value}/{name}", p.detach(), step
            )
    def _log_gradients(self, name: str, p: torch.Tensor, step: int):
        if p.grad is not None and TrainingPlot.GRADIENT_NORM in self.plots:
            self.writer.add_scalar(
                f"{TrainingPlot.GRADIENT_NORM.value}/{name}", p.grad.norm().item(), step
            )
        if p.grad is not None and TrainingPlot.GRADIENT_HISTOGRAM in self.plots:
            self.writer.add_histogram(
                f"{TrainingPlot.GRADIENT_HISTOGRAM.value}/{name}", p.grad.detach(), step
            )
    @torch.no_grad()
    def log_gradient_norm(self, step: int, total_norm: Tensor):
        # clip_grad_norm_ returns the total norm BEFORE clipping; the per-parameter
        # Gradients/norm/* tags are written after clipping, so this keeps the true magnitude visible.
        if TrainingPlot.GRADIENT_NORM in self.plots and self._record_scalar(step):
            self.writer.add_scalar(f"{TrainingPlot.GRADIENT_NORM.value}/total_pre_clip", total_norm, step + 1)

    def _log_updates(self, snapshot: dict[str, torch.Tensor], name: str, p: torch.Tensor, step: int):
        old = snapshot[name]
        delta = p.detach() - old  # Actual optimizer update
        if TrainingPlot.UPDATE_NORM in self.plots:
            self.writer.add_scalar(f"{TrainingPlot.UPDATE_NORM.value}/{name}", delta.norm().item(), step)
        if TrainingPlot.RELATIVE_UPDATE in self.plots:
            self.writer.add_scalar(
                f"{TrainingPlot.RELATIVE_UPDATE.value}/{name}",
                (delta.norm() / old.norm().clamp_min(1e-12)).item(),
                step,
            )
        if TrainingPlot.UPDATE_HISTOGRAM in self.plots:
            self.writer.add_histogram(
                f"{TrainingPlot.UPDATE_HISTOGRAM.value}/{name}", delta, step
            )

    @torch.no_grad()
    def flush_pending(self, step: int):
        if self.window_count > 0:
            if TrainingPlot.TRAINING_LOSS in self.plots:
                self._log_training_loss(
                    (self.window_loss / self.window_count).item(),
                    step,
                )
            self._reset_window()
        self.writer.flush()

    @torch.no_grad()
    def log_features(self, data: dict | Tensor, name: str, step: int):
        # Log the features output separately by each layer of the feature extractors.
        valid_types = self.get_valid_metric_types(step) # see if this step requires any type of plots updating
        if not valid_types:
            return
        if isinstance(data, dict):
            for k, v in data.items():
                self.log_features(v, f"{name}/{k}", step) # the input data could be nested dict
        elif isinstance(data, Tensor) and data.is_floating_point() and data.numel() > 0:
            values = data.detach().float().reshape(-1)
            finite_values = values[torch.isfinite(values)]
            if finite_values.numel() == 0:
                return
            metrics = {}
            tag = f"features/{name}"
            if PlotTypes.ADD_SCALAR in valid_types:
                metrics[(f"{tag}/mean", PlotTypes.ADD_SCALAR)] = finite_values.mean()
                metrics[(f"{tag}/std", PlotTypes.ADD_SCALAR)] = finite_values.std(unbiased=False)
            if PlotTypes.ADD_HISTOGRAM in valid_types:
                stride = max(1, (finite_values.numel() + 5000) // 5001)
                metrics[(tag, PlotTypes.ADD_HISTOGRAM)] = finite_values[::stride].float().cpu()
            self._log_metrics(step + 1, metrics)

    def get_metrics_callbacks(self, is_training: bool, step: int) -> dict[tuple[str, PlotTypes], CallableTypes]:
        # Select the callbacks need to run at current training step or eval end (when step == 0)
        # It is needed because at different steps there would be different metrics to record.
        if is_training:
            call_back_funcs = self.training_callbacks
        else:
            call_back_funcs = self.eval_callbacks
        metrics_callbacks = dict()
        if not call_back_funcs:
            return metrics_callbacks
        valid_metric_types = self.get_valid_metric_types(step, ignore_case=None)
        if len(valid_metric_types) == 0:
            return metrics_callbacks
        for key, func in call_back_funcs.items():
            if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], PlotTypes) and key[1] in valid_metric_types:
                metrics_callbacks[key] = func #key[0] is metric name key[1] is metric plot type
        return metrics_callbacks

    @torch.inference_mode()
    def get_metrics(self, metrics_callbacks: dict[tuple[str, PlotTypes], CallableTypes], all_targets: TensorOrDict, all_predictions: TensorOrDict, *args, **kwargs) -> dict[tuple[str, PlotTypes], float | int | Tensor] | None:
        if len(metrics_callbacks) == 0 or all_targets is None or all_predictions is None:
            return None
        eval_metrics = {}
        all_targets = self.detach_data(all_targets)
        all_predictions = self.detach_data(all_predictions)
        for key, func in metrics_callbacks.items():
            # inside the callback func, all_targets and all_predictions should be detached, and they could be dictionaries of Tensors.
            output = func(all_targets, all_predictions, *args, **kwargs)
            if isinstance(output, dict):
                for (name, plot_type), value in output.items():
                    eval_metrics[(f"{key[0]}/{name}", plot_type)] = value # The original plot_type key[1] will be ignored
            elif key[1] == PlotTypes.MIXED_PLOTS:
                raise TypeError("MIXED_PLOTS callback must return a dictionary.")
            else:
                eval_metrics[key] = output
        return eval_metrics

    def register_training_metrics_functions(self, key: tuple[str, PlotTypes], func: CallableTypes):
        self.training_callbacks[(key[0], PlotTypes(key[1]))] = func

    def register_eval_metrics_functions(self, key: tuple[str, PlotTypes], func: CallableTypes):
        self.eval_callbacks[(key[0], PlotTypes(key[1]))] = func

    @staticmethod
    def detach_data(data: Any, eval_batch_to_cpu: bool = False) -> Any:
        if isinstance(data, Tensor):
            return data.detach().cpu() if eval_batch_to_cpu else data.detach()
        if isinstance(data, dict):
            return {k: TrainingMonitor.detach_data(v, eval_batch_to_cpu) for k, v in data.items()}
        if isinstance(data, list):
            return [TrainingMonitor.detach_data(v, eval_batch_to_cpu) for v in data]
        if isinstance(data, tuple):
            return tuple(TrainingMonitor.detach_data(v, eval_batch_to_cpu) for v in data)
        return data

    def reset_batch_data(self):
        self.total_predictions = []
        self.total_targets = []

    @torch.no_grad()
    def record_batch(self, predictions: TensorOrDict, y_batch: TensorOrDict, eval_batch_to_cpu: bool = False):
        self.total_predictions.append(self.detach_data(predictions, eval_batch_to_cpu))
        self.total_targets.append(self.detach_data(y_batch, eval_batch_to_cpu))

    @staticmethod
    def concat_batch_data(data: list) -> TensorOrDict | None:
        if not data:
            return None
        if isinstance(data[0], Tensor):
            return torch.cat(data, dim=0)
        if isinstance(data[0], dict):
            return {
                k: TrainingMonitor.concat_batch_data([batch[k] for batch in data])
                for k in data[0]
            }
        raise TypeError(f"Unsupported batch data type: {type(data[0])}")

    def get_batch_data(self) -> tuple[TensorOrDict | None, TensorOrDict | None]:
        return (
            self.concat_batch_data(self.total_predictions),
            self.concat_batch_data(self.total_targets)
        )
