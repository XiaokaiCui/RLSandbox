from dataclasses import dataclass, field
import torch
from ..utils.abstract import AbstractConfig

@dataclass(frozen=True)
class BaseFeatureExtractorConfig(AbstractConfig):
    pass

@dataclass(frozen=True)
class DeviceTransConfig(BaseFeatureExtractorConfig):
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")