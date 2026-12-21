from .lstm import LSTMModel
from ..core.constants import ModelTypes
from .configs import LSTMModelConfig
MODEL_REGISTRY = {
    ModelTypes.LSTM: LSTMModel,
}

MODEL_CONFIG_REGISTRY = {
    ModelTypes.LSTM: LSTMModelConfig,
}