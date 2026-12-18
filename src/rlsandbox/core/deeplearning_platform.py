from pathlib import Path
import torch
import shlex
import shutil
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from .logger import Logger
import os
from .configs import PlatformConfig, adopt_platform_directory
from ..feature_extractors.feature_stacker import FeatureExtractorStack, get_feature_extractor_from_config
from .monitor import TrainingMonitor
from .constants import PlotTypes, RUNNING_STAT_LAYERS, LossReductionTypes, LossWeightTypes
from ..losses.loss_wrappers import LossWrapper
from ..utils.utils import handle_device, get_loss_from_config, get_model_from_config, get_optimiser_from_config, validate_device_setting, resolve_runtime_object
from ..utils.annotations import CallableTypes, NullableDict

class DeepLearningPlatform:
    def __init__(
            self,
            config: PlatformConfig,
            train_loader: DataLoader,
            *,
            model: nn.Module | None = None,
            optimiser: Optimizer | None = None,
            eval_loader: DataLoader | None = None,
            loss_fn: CallableTypes | None = None,
            feature_extractor: FeatureExtractorStack | None = None

    ):
        self.train_loader, self.eval_loader, self.clip_norm = train_loader, eval_loader, config.clip_norm
        self.print_freq, self.global_step = config.batch_print_freq, 0
        self.best_epoch, self.current_epoch, self.best_loss = None, 0, None # set before load() so a resume can overwrite them
        self.logger = Logger()
        self.logger.reset_logger()
        self.best_model_path = config.best_model_path
        if self.best_model_path is not None:
            self.logger.info(f"The best model path: {self.best_model_path}")
        self.device = handle_device(config.device)
        self.platform_directory = config.platform_directory
        self._owns_platform_directory = adopt_platform_directory(self.platform_directory)
        if model is None and optimiser is not None:
            raise ValueError("Cannot supply an optimiser without its corresponding model.")
        if config.loss is None:
            raise ValueError("config.loss should not be None!")
        if model is None:
            if config.network is None:
                raise ValueError("config.network should not be None when not providing a model!")
            model = get_model_from_config(config.network, self.train_loader)
        model = model.to(self.device) # ensure the model is on the correct device
        self.model = model
        self.model_input_unpack = config.network.input_unpack if config.network is not None else False
        if feature_extractor is None:
            self.feature_extractor = get_feature_extractor_from_config(
                spec=config.feature_extractor, device=self.device
            )
        else:
            self.feature_extractor = feature_extractor
        self.feature_extractor.to(self.device)
        if self._owns_platform_directory:
            self.logger.info(
                f"The platform directory {self.platform_directory} was created by RLSandbox and is "
                "removed by close() (load/copy your files before closing)."
            )
        elif config.reuse_directory and self.best_model_path is not None and self.best_model_path.is_file():
            self.logger.info(f"Resuming from previous checkpoint as your set: reuse_directory as True, In {self.best_model_path}, the model, feature extractor must match the ones you passed into the platform, the optimiser will be later initiated by your setting rather than load from the checkpoint. Call the load function again if you want to reuse the optimiser from the checkpoint.")
            self.optimiser = None
            self.load(self.best_model_path)
        if optimiser is None:
            if config.optimiser is None:
                raise ValueError("optimiser and config.optimiser cannot both be None!")
            optimiser = get_optimiser_from_config(model, self.feature_extractor, config.optimiser)
        else:
            optimised_param_ids = {id(p) for group in optimiser.param_groups for p in group["params"]}
            feature_extractor_params = [p for p in self.feature_extractor.parameters() if p.requires_grad and id(p) not in optimised_param_ids]
            if feature_extractor_params:
                optimiser.add_param_group({
                    "params": feature_extractor_params,
                    "lr": self.feature_extractor.lr if getattr(self.feature_extractor, "lr", None) is not None else optimiser.param_groups[0]["lr"]}
                )
        validate_device_setting(
            model_params=list(model.parameters()), feature_extractor_params=list(self.feature_extractor.parameters()),
            optimiser=optimiser, device=self.device) # ensure the model and the optimiser is paired
        self._skip_may_update_running_stats = any(
            isinstance(module, RUNNING_STAT_LAYERS)
            and module.track_running_stats
            for module in self.model.modules()
        ) # whether it is safe to trust running stats
        self.optimiser = optimiser
        if loss_fn is None:
            if config.loss.loss_type is None:
                raise ValueError("loss_fn and config.loss_type cannot both be None.")
            loss_fn = get_loss_from_config(config.loss)
        if config.loss.reduction_func is not None and isinstance(config.loss.reduction_func, str):
            reduction_func = resolve_runtime_object(config.loss.reduction_func, LossReductionTypes)
        else:
            reduction_func = config.loss.reduction_func
        if reduction_func is not None:
            assert isinstance(reduction_func, (LossReductionTypes, CallableTypes)), f'The type of reduction_func should be in (LossReductionTypes, CallableTypes) but got {type(reduction_func)}'
        if config.loss.weight_func is not None and isinstance(config.loss.weight_func, str):
            weight_func = resolve_runtime_object(config.loss.weight_func, LossWeightTypes)
        else:
            weight_func = config.loss.weight_func
        if weight_func is not None:
            if not isinstance(weight_func, (LossWeightTypes, CallableTypes)):
                raise TypeError(f'Invalid weight_func type: {type(weight_func)}')
        self.wrapped_loss = LossWrapper(
            loss_fn, loss_config=config.loss.loss_config, reduction_func=reduction_func, weight_func=weight_func,
            batch_checks=config.batch_checks, device=self.device, **config.loss.wrapper_kwargs
        )
        self.monitor = (
            TrainingMonitor(self.model, self.optimiser, str(self.device), config.monitor_config, feature_extractor=self.feature_extractor)
            if config.monitor_config is not None else None
        )
        if self.monitor is not None:
            self.logger.info(
                f"Start TensorBoard with: tensorboard --logdir {shlex.quote(str(config.monitor_config.monitor_logdir))}"
            )
            self.feature_extractor.register_monitor(self.monitor)
        self.eval_batch_to_cpu = config.big_eval_dataset and self.device.type != "cpu" # when eval set is huge
        self.eval_per_epoch = config.eval_per_epoch if self.eval_loader is not None else None
        if self.eval_per_epoch is not None and self.eval_per_epoch <= 0:
            raise ValueError("eval_per_epoch must be positive or None.")
        if any(p.device != self.device for p in self.model.parameters()):
            raise ValueError(f"Move the model to {config.device} before creating the optimizer.")
        if self.monitor is not None:
            self.logger.info(f"The monitor path: {config.monitor_config.monitor_directory}")

    def train_one_epoch(self, *, feature_kwargs: NullableDict=None, monitor_kwargs: NullableDict=None) -> float:
        self.model.train()
        self.feature_extractor.train()
        self.wrapped_loss.train()
        self.wrapped_loss.reset_indicators()
        for batch_idx, (x_batch, y_batch) in enumerate(self.train_loader, 1):
            self.optimiser.zero_grad()
            step_before = self.global_step
            output, loss_kwargs = self.feature_extractor(x_batch=x_batch, y_batch=y_batch, monitor_step=step_before, **(feature_kwargs or {}))
            predictions = (
                self.model(**output['x_batch'])
                if self.model_input_unpack and isinstance(output['x_batch'], dict)
                else self.model(output['x_batch'])
            )
            loss, batch_numerator, batch_denominator = self.wrapped_loss(
                predictions, output['y_batch'], training=True, batch_idx=batch_idx, **loss_kwargs
            )
            loss.backward()
            if self.clip_norm is not None:
                non_clip_g_norm = torch.nn.utils.clip_grad_norm_(
                    (p for group in self.optimiser.param_groups for p in group["params"]),
                    self.clip_norm
                )
                if self.monitor is not None:
                    self.monitor.log_gradient_norm(step_before, non_clip_g_norm)

            before = self.monitor.snapshot(step_before) if self.monitor is not None else None
            self.optimiser.step()
            self.global_step += 1
            if self.monitor is not None:
                training_metrics = self.monitor.get_metrics(
                    self.monitor.get_metrics_callbacks(is_training=True, step=step_before),
                    output['y_batch'], predictions, **(monitor_kwargs or {})
                )
                self.monitor.log_training(
                    step_before, batch_numerator.detach(), batch_denominator.detach(),
                    before, training_metrics
                )
            if self.print_freq and batch_idx % self.print_freq == 0:
                epoch_loss = self.wrapped_loss.aggregate_epoch()
                self.logger.info(
                    f'The average loss at batch step: {batch_idx} | global step: {self.global_step} '
                    f'of the current epoch is {epoch_loss:.6f}'
                )
        if self.wrapped_loss.unscored_batch_seen.item():
            self.logger.warning(
                "At least one training batch had no scored samples but still "
                "reached optimiser.step() because batch_checks=False. "
                "Momentum or weight decay may have changed parameters. "
                "Set batch_checks=True to raise an error when these occur."
            )
        if self.monitor is not None:
            self.monitor.flush_pending(self.global_step)
        epoch_loss = self.wrapped_loss.aggregate_epoch()
        invalid_epoch = (
                ~torch.isfinite(epoch_loss)
                | self.wrapped_loss.invalid_batch_seen
        )
        status = torch.where(
            self.wrapped_loss.total_batch_weights == 0, 1,
            torch.where(invalid_epoch, 2, 0),
            )
        code = int(status.item())
        if code == 1:
            raise ValueError("Training DataLoader produced no valid samples.")
        if code == 2:
            raise ValueError("Training encountered a non-finite loss or a zero mean-reduction divisor.")
        return epoch_loss.item()

    @torch.inference_mode() # inference mode can reduce overhead further by also disabling some tensor bookkeeping
    def evaluate(self, eval_metric, *, feature_kwargs: NullableDict=None, monitor_kwargs: NullableDict=None) -> float:
        assert self.eval_loader is not None, "self.eval_loader should not be None in evaluate()"
        self.model.eval()
        self.feature_extractor.eval()
        self.wrapped_loss.eval()
        if self.monitor is not None:
            self.monitor.reset_batch_data()
        self.wrapped_loss.reset_indicators()
        for x_batch, y_batch in self.eval_loader:
            # Make eval_step for now to disable the evaluation feature extractor monitoring
            eval_step = None
            output, loss_kwargs = self.feature_extractor(x_batch=x_batch, y_batch=y_batch, monitor_step=eval_step, **(feature_kwargs or {}))
            predictions = (
                self.model(**output['x_batch'])
                if self.model_input_unpack and isinstance(output['x_batch'], dict)
                else self.model(output['x_batch'])
            )
            loss, batch_numerator, batch_denominator = self.wrapped_loss(
                predictions, output['y_batch'], training=False, batch_idx=1, **loss_kwargs
            )
            if self.monitor is not None and len(self.monitor.eval_callbacks) > 0:
                self.monitor.record_batch(predictions, output['y_batch'], eval_batch_to_cpu=self.eval_batch_to_cpu)
        epoch_loss = self.wrapped_loss.aggregate_epoch()
        status = torch.where(
            self.wrapped_loss.total_batch_weights == 0, 1,
            torch.where(~torch.isfinite(epoch_loss), 2, 0),
            )
        code = int(status.item())          # one readback per evaluation
        if code == 1:
            raise ValueError("Evaluation DataLoader produced no valid samples.")
        if code == 2:
            raise ValueError("Evaluation produced a non-finite loss.")
        avg_loss = epoch_loss.item()
        eval_metrics = None
        if self.monitor is not None:
            if self.monitor.eval_callbacks:
                all_predictions, all_targets = self.monitor.get_batch_data()
                if all_predictions is not None and all_targets is not None:
                    eval_metrics = self.monitor.get_metrics(
                        self.monitor.get_metrics_callbacks(is_training=False, step=0), # use step = 0 to record every evaluation
                        all_targets, all_predictions, **(monitor_kwargs or {})
                    )
            self.monitor.log_evaluation(self.global_step, avg_loss, eval_metrics)
            self.monitor.reset_batch_data()
        if eval_metric is None or eval_metrics is None:
            return avg_loss

        metric_values = [v for key, v in eval_metrics.items() if key[0]==eval_metric]
        if not metric_values:
            raise ValueError(f"Evaluation metric '{eval_metric}' was not found.")
        eval_metric_value = metric_values[0]
        if isinstance(eval_metric_value, float) or (isinstance(eval_metric_value, Tensor) and torch.is_floating_point(eval_metric_value)):
            return eval_metric_value if isinstance(eval_metric_value, float) else eval_metric_value.item()
        else:
            print(f"Expect the {eval_metric} is a float, but got: {type(eval_metric_value)}")
            return avg_loss

    def train(self, epochs: int, patience: int | None = None, eval_metric: str | None = None, feature_kwargs: NullableDict=None, monitor_kwargs: NullableDict=None):
        """
        :param epochs: how many new epochs to train, can start from a checkpoint, the epoch and best_epoch would inherit from the checkpoint
        :param patience: early stop control to avoid overfitting, the training will stop at the epoch of patience + best_epoch if it does see any improvement since best_epoch
        """
        if self.best_loss is None:
            self.best_loss = float("inf")
        if patience is not None:
            if patience < 1:
                raise ValueError("patience must be positive or None.")
            if self.eval_loader is not None and self.eval_per_epoch is not None and patience % self.eval_per_epoch !=0:
                raise ValueError(f"patience: {patience} should be n-fold of self.eval_per_epoch: {self.eval_per_epoch}")
        start_epoch = self.current_epoch
        for epoch in range(start_epoch, start_epoch + epochs):
            train_loss = self.train_one_epoch(feature_kwargs=feature_kwargs, monitor_kwargs=monitor_kwargs)
            self.current_epoch += 1
            if self.eval_loader is not None and self.eval_per_epoch is not None:
                if (epoch - start_epoch) % self.eval_per_epoch == 0: # intentional: the first epoch will be forced to evaluate
                    val_loss = self.evaluate(eval_metric, feature_kwargs=feature_kwargs, monitor_kwargs=monitor_kwargs)
                    self.logger.info(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | eval_loss={val_loss:.4f}")
                    self.save_best_model(epoch, val_loss)
                    checked_early_stop = True
                else:
                    self.logger.info(f"Epoch {epoch:02d} | train_loss={train_loss:.4f}")
                    checked_early_stop = False
            else:
                self.logger.info(f"Epoch {epoch:02d} | train_loss={train_loss:.4f}")
                self.save_best_model(epoch, train_loss)
                checked_early_stop = True
            if checked_early_stop and patience is not None and self.best_epoch is not None and epoch - self.best_epoch >= patience:
                self.logger.info(f'Early stop at epoch: {epoch}, best metric is: {self.best_loss}')
                break

    def save_best_model(self, epoch: int, loss: float):
        if loss < self.best_loss:
            self.best_epoch = epoch
            self.best_loss = loss
        else:
            return
        if self.best_model_path is not None:
            path = Path(self.best_model_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model": self.model.state_dict(),
                "feature_extractor": self.feature_extractor.state_dict(),
                "optimiser": self.optimiser.state_dict(),
                "optimiser_class": type(self.optimiser).__name__,
                "global_step": self.global_step,
                "best_epoch": self.best_epoch,
                "best_loss": self.best_loss,
            }, path)
            self.logger.info(f'The best model (loss: {loss}) has been saved to {path}')
            if self.monitor is not None:
                self.monitor.writer.flush()

    def load(self, path: os.PathLike[str] | str | None = None):
        if path is None:
            if self.best_model_path is not None:
                path = self.best_model_path
            else:
                raise ValueError('self.best_model_path and path cannot both be None!')
        state = torch.load(path, weights_only=True, map_location="cpu")
        self.model.load_state_dict(state["model"])
        self.feature_extractor.load_state_dict(state["feature_extractor"])
        if self.optimiser is not None:
            saved_class = state.get("optimiser_class")
            live_class = type(self.optimiser).__name__
            if saved_class is not None and saved_class != live_class:
                raise ValueError(f"The checkpoint optimiser is {saved_class}, but this platform uses {live_class}. Re-run with {saved_class} to reuse its optimiser state, or skip load() to start the optimiser fresh.")
            self.optimiser.load_state_dict(state["optimiser"])
        self.global_step = int(state["global_step"])
        self.best_loss = float(state["best_loss"])
        self.best_epoch = int(state["best_epoch"])
        self.current_epoch = self.best_epoch + 1 # simply resume a best state without anything changed may cause unnecessary rerun from the best epoch to the latest epoch before early stop

    def close(self):
        if self.monitor is not None:
            self.monitor.writer.close()
        if self._owns_platform_directory:
            self._owns_platform_directory = False # close() is idempotent and a shared config stays safe
            shutil.rmtree(self.platform_directory, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
