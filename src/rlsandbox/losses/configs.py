from dataclasses import dataclass
from ..utils.abstract import AbstractConfig

@dataclass(frozen=True)
class BaseLossConfig(AbstractConfig):
    pass

@dataclass(frozen=True)
class MSEConfig(BaseLossConfig):
    pass