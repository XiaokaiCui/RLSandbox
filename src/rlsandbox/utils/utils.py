
import torch
from ..core.constants import LossTypes
from ..losses import LOSS_REGISTRY
from torch import nn
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from ..networks import MODEL_REGISTRY
from ..optimisers import OPTIMISER_REGISTRY
from torch.optim import Optimizer
from torch.utils.data import DataLoader, TensorDataset, Subset
import inspect
from enum import Enum
from ..utils.annotations import CallableTypes, FunctionAndPartial
import sys
from functools import partial
from types import FunctionType
from ..utils.abstract import AbstractConfig, AbstractType, AbstractSpec

def resolve_runtime_object(
        name: str, enum_class: type[Enum] | None = None, namespace: dict | None = None,
        inner_kwargs: dict | None = None, verbose: bool = False
) -> Enum | nn.Module | FunctionAndPartial:
    """
    Resolve a named runtime object from an Enum or runtime namespace.
    Searches Enum members by name or value, then resolves nn.Module classes,
    existing module instances, or locally defined functions (including partials).
    Uses inner_kwargs to initialize modules, bind function arguments, or update
    existing module attributes.
    Raises TypeError for an invalid Enum class and ValueError if resolution fails.
    """
    inner_kwargs = inner_kwargs or {}
    if enum_class is not None: # search both name and values of the input Enum class, return if find one.
        if not isinstance(enum_class, type) or not issubclass(enum_class, Enum):
            raise TypeError("enum_class must be an Enum class or None.")
        if name in enum_class.__members__:
            return enum_class.__members__[name]
        for member in enum_class:
            if str(member.value) == name:
                return member
    if namespace is None:
        namespace = vars(sys.modules["__main__"])
    # Search classes in the runtime namespace and don't search functions in the imported modules.
    obj = namespace.get(name)
    if inspect.isclass(obj) and issubclass(obj, nn.Module) and obj.__name__ == name:
        try:
            inspect.signature(obj).bind(**inner_kwargs) # Make sure all required constructor arguments are supplied.
        except (TypeError, ValueError):
            pass
        else:
            return obj(**inner_kwargs) # return an instance of the class
    # Search only top-level functions defined in the runtime namespace. No imported function included.
    if isinstance(obj, FunctionAndPartial):
        original_func = obj
        while isinstance(original_func, partial):
            original_func = original_func.func
        if isinstance(original_func, FunctionType):
            if (original_func.__module__ == namespace.get("__name__")
                    and original_func.__qualname__ == original_func.__name__
                    and (isinstance(obj, partial) or original_func.__name__ == name)):
                return partial(obj, **inner_kwargs) if inner_kwargs else obj
    if isinstance(obj, nn.Module):
        for k, v in inner_kwargs.items():
            if not hasattr(obj, k):
                raise ValueError(f'The module {name} misses a required attribute: {k}')
            if verbose:
                print(f'Changing the attribute {k} from {getattr(obj, k)} to {v} of the module {name}')
            setattr(obj, k, v)
        return obj
    raise ValueError(f'Cannot find a valid object of the name {name}')

def infer_input_size(train_loader: DataLoader) -> int:
    dataset = train_loader.dataset
    # Unwrap Subset without retrieving samples
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    if hasattr(dataset, "input_size"):
        return int(dataset.input_size)
    if isinstance(dataset, TensorDataset):
        return int(dataset.tensors[0].shape[-1])
    raise ValueError(
        "Cannot infer input_size from dataset metadata. "
        "Define dataset.input_size or specify input_size explicitly."
    )

def get_model_from_config(config: AbstractSpec, train_loader: DataLoader) -> nn.Module:
    if config is None:
        raise ValueError("model and config.network cannot both be None!")
    if config.model_config is not None:
        model_kwargs = config_to_kwargs(config.model_config)
    else:
        model_kwargs = dict()
    if 'input_size' not in model_kwargs or model_kwargs['input_size'] is None:
        model_kwargs['input_size'] = infer_input_size(train_loader)
    return MODEL_REGISTRY[config.model_type](**model_kwargs)

def get_optimiser_from_config(model: nn.Module, feature_extractor: nn.Module, config: AbstractSpec) -> Optimizer:
    if config is not None and config.optimiser_type is not None:
        optimiser_kwargs = config_to_kwargs(config.optimiser_config)
        model_params = [p for p in model.parameters() if p.requires_grad]
        model_param_ids = {id(p) for p in model_params}
        feature_extractor_params = [
            p for p in feature_extractor.parameters()
            if p.requires_grad and id(p) not in model_param_ids
        ]
        optimiser = OPTIMISER_REGISTRY[config.optimiser_type](
            model_params, **optimiser_kwargs
        )
        if feature_extractor_params:
            optimiser.add_param_group({
                "params": feature_extractor_params,
                "lr": feature_extractor.lr if feature_extractor.lr is not None else optimiser.param_groups[0]["lr"]
            })
        return optimiser
    else:
        raise TypeError(f"Cannot create an optimiser from config: {config}")


def get_obj_from_registry(obj_key: AbstractType, kwargs: dict | AbstractConfig | None, registry: dict) -> nn.Module:
    return registry[obj_key](**config_to_kwargs(kwargs))


def get_obj_from_config(config: AbstractSpec, type_name: str, config_name: str, enum_type: type[AbstractType], registry: dict) ->nn.Module | FunctionAndPartial:
    if config is not None and getattr(config, type_name) is not None:
        inner_kwargs = config_to_kwargs(getattr(config, config_name))
        if isinstance(getattr(config, type_name), enum_type):
            obj = getattr(config, type_name)
        else:
            obj = resolve_runtime_object(getattr(config, type_name), enum_type, None, inner_kwargs=inner_kwargs)
        if isinstance(obj, enum_type):
            return get_obj_from_registry(obj, kwargs=inner_kwargs, registry=registry)
        elif isinstance(obj, CallableTypes):
            return obj
        else:
            raise TypeError(f"Invalid object type: {type(obj)}")
    else:
        raise TypeError(f"Cannot create an object from config: {config}")

def get_loss_from_config(config: AbstractSpec) -> nn.Module | FunctionAndPartial:
    return get_obj_from_config(
        config, 'loss_type', 'loss_config', LossTypes, LOSS_REGISTRY
    )

def config_to_kwargs(config: dict | AbstractConfig | None) -> dict:
    if config is None:
        return {}
    if isinstance(config, type) and is_dataclass(config):
        config = config() # should not take an argument
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(f"Unsupported configuration type: {type(config)}")

def validate_device_setting(model, optimiser, device):
    model_params = list(model.parameters())
    optimiser_params = [
        p for group in optimiser.param_groups for p in group["params"]
    ]
    model_ids = {id(p) for p in model_params}
    same_device = (
            all(p.device == device for p in model_params)
            and all(p.device == device for p in optimiser_params)
    )
    same_parameters = all(id(p) in model_ids for p in optimiser_params)
    if not same_device:
        raise ValueError(f"Model and optimisers parameters must be on {device}.")
    if not same_parameters:
        raise ValueError("Optimiser contains parameters not belonging to the model.")

def handle_device(device: str | torch.device) -> torch.device:
    device_str = str(device)
    if device_str == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")
        device_str = f"cuda:{torch.cuda.current_device()}"
    return torch.device(device_str)
