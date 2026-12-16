from ..core.constants import OptimiserTypes
from torch.optim import Adam
from .configs import AdamConfig

OPTIMISER_REGISTRY = {
    OptimiserTypes.ADAM: Adam,
}

OPTIMISER_CONFIG_REGISTRY = {
    OptimiserTypes.ADAM: AdamConfig,
}