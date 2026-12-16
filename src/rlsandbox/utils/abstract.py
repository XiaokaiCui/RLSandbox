from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class AbstractConfig:
    pass
@dataclass(frozen=True)
class AbstractSpec:
    pass
class AbstractType(StrEnum):
    pass