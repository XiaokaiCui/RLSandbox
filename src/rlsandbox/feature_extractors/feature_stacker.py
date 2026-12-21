import torch
from torch import nn, Tensor
from ..core.monitor import TrainingMonitor
from ..core.constants import LossTypes, FeatureExtractorTypes
from torch import nn
from ..feature_extractors import FEATURE_EXTRACTOR_REGISTRY
from ..feature_extractors.feature_extractors import DeviceTransFE
from ..core.configs import FeatureExtractorSpecs
from ..utils.annotations import CallableTypes, FunctionAndPartial
from ..utils.utils import config_to_kwargs, get_obj_from_registry, resolve_runtime_object, handle_device
from typing import List
from enum import Enum

class FunctionFE(nn.Module):
    def __init__(self, func: FunctionAndPartial):
        super().__init__()
        self.func = func

    def forward(self, x_batch: Tensor | dict, y_batch: Tensor | dict, **kwargs) -> dict:
        return self.func(x_batch, y_batch, **kwargs)

class FeatureExtractorStack(nn.Module):
    # DeviceTransFE is a must-have feature extractor
    def __init__(self, extractors: list[CallableTypes], device: str | torch.device, init_lr: float | None = None, batch_loss_kwargs_func: CallableTypes | None = None):
        super().__init__()
        self.monitor = None
        self._monitor_step = None
        self.lr = init_lr
        modules: List[nn.Module] = [DeviceTransFE(device=device)]
        for extractor in extractors:
            if isinstance(extractor, DeviceTransFE):
                continue # skip custom defined DeviceTransFE
            if isinstance(extractor, nn.Module):
                modules.append(extractor)
            elif isinstance(extractor, FunctionAndPartial):
                modules.append(FunctionFE(extractor))
            else:
                raise TypeError(f"Invalid feature extractor type: {type(extractor)}")
        self.extractors = nn.ModuleList(modules)
        if batch_loss_kwargs_func is not None:
            if isinstance(batch_loss_kwargs_func, nn.Module):
                self.loss_kwargs_layer = batch_loss_kwargs_func
            elif isinstance(batch_loss_kwargs_func, FunctionAndPartial):
                self.loss_kwargs_layer = FunctionFE(batch_loss_kwargs_func)
            else:
                raise TypeError(f"Invalid feature extractor type: {type(batch_loss_kwargs_func)}")
        else:
            self.loss_kwargs_layer = None

    def register_monitor(self, monitor: TrainingMonitor | None = None):
        self.monitor = monitor
        if self.monitor is not None:
            if self.loss_kwargs_layer is not None:
                self.loss_kwargs_layer.register_forward_hook(self.create_monitor_hook('batch_loss_kwargs'), with_kwargs=True)
            for idx, extractor in enumerate(self.extractors):
                extractor.register_forward_hook(self.create_monitor_hook(idx), with_kwargs=True) # run after each extractor forward function

    def create_monitor_hook(self, idx: int | str):
        def hook(module, args, kwargs, output):
            """
            The argument of the hook function is fixed by pytorch. This is for monitoring.
            Each output metric from each layer of extractor will be recoded with mean, std and histogram.
            Later, there will be a control add to the monitor config to limit the metrics in the monitoring.
            :param module: The nn.Module whose forward() just executed.
            :param args: It is None in this case, because no args is provided to extractor.
            :param kwargs: the dictionary kwargs we provided to extractor because with_kwargs=True is set
            :param output: Whatever the module's forward() returned.
            :return: Hook function return nothing here, because it is only for monitoring metrics.
            """
            if self.monitor is not None and self._monitor_step is not None:
                mode = "train" if self.training else "eval" # eval is not in use for now due to monitor_step=None set in eval
                layer_name = f"{mode}/{idx}_{type(module).__name__}"
                self.monitor.log_features(output, layer_name, self._monitor_step)
        return hook

    def forward(
            self, x_batch: Tensor | dict, y_batch: Tensor | dict,
            monitor_step: int | None = None, **kwargs
    ) -> tuple[dict, dict | None]:
        output = {'x_batch': x_batch, 'y_batch': y_batch}
        kwargs.update(output)
        self._monitor_step = monitor_step
        try:
            for extractor in self.extractors:
                new_output = extractor(**kwargs)
                if not isinstance(new_output, dict) or 'x_batch' not in new_output or 'y_batch' not in new_output:
                    raise TypeError(f'Feature extractor must return a dictionary containing x_batch and y_batch, but got {new_output}!')
                output.update(new_output)
                kwargs.update(new_output)
            loss_kwargs = self.loss_kwargs_layer(**kwargs) if self.loss_kwargs_layer is not None else {}
            if not isinstance(loss_kwargs, dict):
                raise TypeError("loss_kwargs_layer must return a dictionary.")
        finally:
            self._monitor_step = None
        return output, loss_kwargs

    def to(self, *args, **kwargs):
        # override the original 'to' function to force the device setting consistent between DeviceTransFE and FeatureExtractorStack
        result = super().to(*args, **kwargs)
        device = kwargs.get("device")
        if args:
            if isinstance(args[0], (str, torch.device)):
                device = args[0]
            elif isinstance(args[0], Tensor):
                device = args[0].device
        if device is not None:
            self.extractors[0].device = handle_device(device)
        return result

def get_feature_extractor_from_config(spec: FeatureExtractorSpecs | None, device: str | torch.device) -> FeatureExtractorStack:
    if spec is None:
        return FeatureExtractorStack([], device=device)
    extractor_types = spec.feature_extractor_type or []
    extractor_configs = spec.feature_extractor_config
    if extractor_configs is not None and len(extractor_types) != len(extractor_configs):
        raise ValueError("Feature extractor types and configurations must have matching lengths.")
    extractors = []
    for idx, extractor_type in enumerate(extractor_types):
        extractor_config = extractor_configs[idx] if extractor_configs is not None else None
        inner_kwargs = config_to_kwargs(extractor_config)
        extractor = extractor_type
        if not isinstance(extractor_type, FeatureExtractorTypes):
            extractor = resolve_runtime_object(
                extractor_type, FeatureExtractorTypes, inner_kwargs=inner_kwargs
            )
        if isinstance(extractor, FeatureExtractorTypes):
            extractor = get_obj_from_registry(extractor, inner_kwargs, FEATURE_EXTRACTOR_REGISTRY, f"{type(spec).__name__}.feature_extractor_type")
        if not isinstance(extractor, CallableTypes):
            raise TypeError(f"Invalid feature extractor type: {type(extractor)}")
        extractors.append(extractor)
    if spec.batch_loss_kwargs_func is not None:
        batch_loss_kwargs_config = config_to_kwargs(spec.batch_loss_kwargs_config)
        batch_loss_kwargs_func = resolve_runtime_object(
            spec.batch_loss_kwargs_func, inner_kwargs=batch_loss_kwargs_config
        )
        if isinstance(batch_loss_kwargs_func, Enum):
            raise TypeError(f'batch_loss_kwargs_func should not be a Enum object!')
    else:
        batch_loss_kwargs_func = None
    return FeatureExtractorStack(extractors, device=device, init_lr=spec.init_lr, batch_loss_kwargs_func=batch_loss_kwargs_func)