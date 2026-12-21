from dataclasses import dataclass
from ..utils.abstract import AbstractConfig

@dataclass(frozen=True)
class BaseOptimiserConfig(AbstractConfig):
    pass

@dataclass(frozen=True)
class AdamConfig(BaseOptimiserConfig):
    lr: float = 1e-3