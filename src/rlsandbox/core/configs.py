from dataclasses import dataclass, field, replace, is_dataclass
from collections.abc import Sequence
import torch
from typing import Tuple
from typing import Annotated
from pydantic import Field as PydanticField, TypeAdapter
from datetime import datetime
from .constants import TrainingPlot, LossTypes, ModelTypes, LossWeightTypes, LossReductionTypes, FeatureExtractorTypes, \
    PlotTypes, OptimiserTypes
from ..networks.configs import BaseModelConfig
from ..optimisers.configs import BaseOptimiserConfig
from ..losses.configs import BaseLossConfig
from ..feature_extractors.configs import BaseFeatureExtractorConfig, DeviceTransConfig
from ..utils.annotations import NullableDict, NullableStr
from ..utils.abstract import AbstractSpec
from ..utils.utils import handle_device
import atexit
import shutil
import tempfile
import warnings
from pathlib import Path

_AUTO_PLATFORM_DIRS: set[Path] = set()

def create_temp_directory() -> Path:
    path = Path(tempfile.mkdtemp(prefix="rl_sandbox_model_"))
    _AUTO_PLATFORM_DIRS.add(path)
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    warnings.warn(
        f"No platform_directory provided. {path} will be automatically "
        "deleted when DeepLearningPlatform.close() runs or Python exits normally. Provide a directory to preserve your files.",
        UserWarning,
        stacklevel=3
    )
    return path

def adopt_platform_directory(path: Path) -> bool:
    """
      Claim the right to delete an auto-created platform directory.
      Returns True at most once per directory: a user-provided path is never claimed, and a
      second platform reusing the same config gets False so its close() is a no-op.
    """
    if path in _AUTO_PLATFORM_DIRS:
        _AUTO_PLATFORM_DIRS.discard(path)
        return True
    return False

@dataclass(frozen=True)
class ModelSpec(AbstractSpec):
    model_type: ModelTypes = ModelTypes.LSTM # The model object should be provided directly to deeplearning_platform rather than config here, here is only for experimentation
    model_config: Annotated[NullableDict | BaseModelConfig, PydanticField(union_mode="left_to_right")] = None
    input_unpack: bool = False # when the input of the model is a dictionary, whether to unpack it with **input

@dataclass(frozen=True)
class BaseConfig:
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    platform_directory: Path = field(default_factory=create_temp_directory)

@dataclass(frozen=True)
class OptimiserSpec(AbstractSpec):
    optimiser_type: OptimiserTypes = OptimiserTypes.ADAM # The optimiser object should be provided directly to deeplearning_platform rather than config here, here is only for experimentation
    optimiser_config: Annotated[NullableDict | BaseOptimiserConfig, PydanticField(union_mode="left_to_right")] = None

@dataclass(frozen=True)
class MonitorConfig:
    plots: set[TrainingPlot] = field(default_factory=lambda: {
        TrainingPlot.TRAINING_LOSS,
        TrainingPlot.EVAL_LOSS,
        TrainingPlot.GRADIENT_NORM,
        TrainingPlot.UPDATE_NORM,
        TrainingPlot.LEARNING_RATE,
    }) # don't use frozenset to make the plots configurable under the frozon config class
    platform_directory: Path | None = None
    writer_folder: str = "rl_sandbox_monitor"
    run_name: str = field(
        default_factory=lambda: "run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    training_callbacks: Sequence[Tuple[str, PlotTypes, str]] | None = None # metric name, metric plot type, metric callback function name
    # a callbacks function takes (all_targets, all_predictions) arguments, when they are Tensors, output data only, when they are dictionaries, it should select:MIXED_PLOTS if there are more than 1 types of plots, output [(sub_metric_name, PlotTypes): data]
    eval_callbacks: Sequence[Tuple[str, PlotTypes, str]] | None = None # metric name, metric plot type, metric callback function name
    # The real recording steps will be: 1 + n * frequency
    scalar_frequency: int = 50 # The first update will be recorded individually for comparison
    histogram_frequency: int = 50 # The first update will be recorded individually for comparison
    mixed_frequency: int = 50 # only for MIXED_PLOTS type metrics from callbacks

    def __post_init__(self):
        if self.platform_directory is not None:
            object.__setattr__(self, "platform_directory", Path(self.platform_directory).expanduser())

    @property
    def monitor_logdir(self) -> Path:
        if self.platform_directory is None:
            raise ValueError("MonitorConfig requires a platform_directory.")
        return self.platform_directory / self.writer_folder

    @property
    def monitor_directory(self) -> Path:
        return self.monitor_logdir / self.run_name

@dataclass(frozen=True)
class LossSpec(AbstractSpec):
    loss_type: LossTypes | NullableStr = LossTypes.MSE # Use str to provide a function/class(nn.Module) name exists in runtime as the loss
    loss_config: Annotated[NullableDict | BaseLossConfig, PydanticField(union_mode="left_to_right")] = None
    reduction_func: LossReductionTypes | NullableStr = None # Use str to provide a function/class(nn.Module) name exists in runtime as the loss
    weight_func: LossWeightTypes | NullableStr = LossWeightTypes.BASIC_MEAN # Use str to provide a function/class(nn.Module) name exists in runtime as the loss
    wrapper_kwargs: dict = field(default_factory=dict) # used for reduction function or weight function kwargs

@dataclass(frozen=True)
class FeatureExtractorSpecs(AbstractSpec):
    # The type and config should be in a 1:1 paired manner, use str and dict to provide custom feature extractors.
    feature_extractor_type: Sequence[FeatureExtractorTypes | str] | None = field(default_factory=lambda: [FeatureExtractorTypes.DEVICE_TRANS])
    feature_extractor_config: Sequence[Annotated[NullableDict | BaseFeatureExtractorConfig, PydanticField(union_mode="left_to_right")]] | None = field(default_factory=lambda: [DeviceTransConfig()])
    batch_loss_kwargs_func: str | None = None # Provide the kwargs as the common_kwargs in loss_wrapper for reduction function and weight function per batch
    batch_loss_kwargs_config: Annotated[NullableDict | BaseFeatureExtractorConfig, PydanticField(union_mode="left_to_right")] = None
    init_lr: float | None = None
    def __post_init__(self):
        if self.feature_extractor_type is not None and self.feature_extractor_config is not None:
            if len(self.feature_extractor_type) != len(self.feature_extractor_config):
                raise ValueError("Feature extractor types and configurations must have matching lengths.")

@dataclass(frozen=True)
class PlatformConfig(BaseConfig):
    network: ModelSpec | None = field(default_factory=ModelSpec)
    optimiser: OptimiserSpec | None = field(default_factory=OptimiserSpec)
    loss: LossSpec = field(default_factory=LossSpec)
    monitor_config: MonitorConfig | None = field(default_factory=MonitorConfig)
    feature_extractor: FeatureExtractorSpecs | None = field(default_factory=FeatureExtractorSpecs)
    batch_checks: bool = False # if check on every batch when there is an invalid batch, enable it sacrifice async and efficiency, turn it to True if you see warnings
    batch_print_freq: int | None = 100
    clip_norm: float | None = None
    best_model_file: NullableStr = "best_model.pt"
    big_eval_dataset: bool = False # If big and use cuda, move the eval batch data to CPU, otherwise stay on GPU
    eval_per_epoch: int | None = 1
    reuse_directory: bool = False  # Allow reusing a non-empty platform directory; nothing in it is deleted

    @property
    def best_model_path(self) -> Path | None:
        return (
            self.platform_directory / self.best_model_file
            if self.best_model_file is not None else None
        )

    def __post_init__(self):
        object.__setattr__(self, "platform_directory", Path(self.platform_directory).expanduser())
        for spec_field, spec_type in (
            ("network", ModelSpec), ("optimiser", OptimiserSpec), ("loss", LossSpec),
            ("feature_extractor", FeatureExtractorSpecs), ("monitor_config", MonitorConfig)
        ):
            spec_value = getattr(self, spec_field)
            if isinstance(spec_value, dict):
                # A nested dict is only usable once it becomes the spec dataclass; the pydantic loader does
                # this already, so a directly constructed config must do the same rather than fail later.
                object.__setattr__(self, spec_field, TypeAdapter(spec_type).validate_python(spec_value))
        if self.platform_directory.exists():
            if not self.platform_directory.is_dir():
                raise NotADirectoryError(f"Not a directory: {self.platform_directory}")
            if not self.reuse_directory and any(self.platform_directory.iterdir()):
                raise FileExistsError(
                    f"Platform directory is not empty: {self.platform_directory}. "
                    "Set reuse_directory=True to allow using an existing non-empty directory."
                )
        if self.monitor_config is not None:
            object.__setattr__(
                self,
                "monitor_config",
                replace(
                    self.monitor_config,
                    platform_directory=self.platform_directory,
                ),
            )
        if self.feature_extractor is not None and self.feature_extractor.feature_extractor_config is not None:
            feature_extractor_config_lst = []
            for feature_extractor_config in self.feature_extractor.feature_extractor_config:
                if is_dataclass(feature_extractor_config) and not isinstance(feature_extractor_config, type) and hasattr(feature_extractor_config, 'device'):
                    feature_extractor_config = replace(feature_extractor_config, device=self.device)
                # Don't handle the dict type feature_extractor_config as it is provided by user.
                elif isinstance(feature_extractor_config, dict) and 'device' in feature_extractor_config:
                    if handle_device(feature_extractor_config["device"]) != handle_device(self.device):
                        raise ValueError(f'Found inconsistent device setting: PlatformConfig device: {self.device}; Feature extractor device: {feature_extractor_config["device"]}')
                feature_extractor_config_lst.append(feature_extractor_config)
            object.__setattr__(
                self,
                "feature_extractor",
                replace(
                    self.feature_extractor,
                    feature_extractor_config=feature_extractor_config_lst,
                ),
            )