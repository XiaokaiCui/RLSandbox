from dataclasses import dataclass
from ..utils.abstract import AbstractConfig
@dataclass(frozen=True)
class BaseModelConfig(AbstractConfig):
    input_size: int | None = None

@dataclass(frozen=True)
class LSTMModelConfig(BaseModelConfig):
    hidden_size: int = 64
    pre_output: int = 32
    output_size: int = 1
    num_layers: int = 2
    dropout: float = 0.15
    add_layer_norm: bool = True
    add_latest_features: bool = True
    add_cell_state: bool = True