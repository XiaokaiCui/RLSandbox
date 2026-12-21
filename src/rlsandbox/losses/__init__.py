from torch import nn
from ..core.constants import LossTypes, LossWeightTypes, LossReductionTypes

LOSS_REGISTRY = {
    LossTypes.MSE: nn.MSELoss,
    LossTypes.MAE: nn.L1Loss,
    LossTypes.HUBER: nn.HuberLoss,
    LossTypes.SMOOTH_L1: nn.SmoothL1Loss,
    LossTypes.CROSS_ENTROPY: nn.CrossEntropyLoss,
    LossTypes.BINARY_CROSS_ENTROPY: nn.BCELoss,
    LossTypes.BCE_WITH_LOGITS: nn.BCEWithLogitsLoss,
    LossTypes.NLL: nn.NLLLoss,
    LossTypes.KL_DIVERGENCE: nn.KLDivLoss,
    LossTypes.POISSON_NLL: nn.PoissonNLLLoss,
    LossTypes.HINGE_EMBEDDING: nn.HingeEmbeddingLoss,
    # LossTypes.COSINE_EMBEDDING: nn.CosineEmbeddingLoss,
    # LossTypes.TRIPLET_MARGIN: nn.TripletMarginLoss,
    # LossTypes.CTCLoss: nn.CTCLoss,
}




LOSS_CONFIG_REGISTRY = {

}