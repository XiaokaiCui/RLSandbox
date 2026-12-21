from enum import StrEnum
import torch.nn as nn
from ..utils.abstract import AbstractType
RUNNING_STAT_LAYERS = (
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
)

class OptimiserTypes(AbstractType):
    ADAM = 'adam'

class ModelTypes(AbstractType):
    LSTM = 'lstm'

class TrainingPlot(StrEnum):
    # Training metrics
    TRAINING_LOSS = "Loss/train"
    LEARNING_RATE = "LR/train"

    # Evaluation metrics
    EVAL_LOSS = "Loss/evaluation"

    # Model parameters
    PARAMETER_NORM = "Parameters/norm"
    PARAMETER_HISTOGRAM = "Parameters/distribution" # raw parameter value distribution

    # Gradients
    GRADIENT_NORM = "Gradients/norm"
    GRADIENT_HISTOGRAM = "Gradients/distribution" # raw gradient value distribution

    # Optimizer updates
    UPDATE_NORM = "Updates/norm"
    RELATIVE_UPDATE = "Updates/relative" # How much the parameter change in relative to old parameters norm
    UPDATE_HISTOGRAM = "Updates/distribution" # raw update value distribution

class PlotTypes(StrEnum):
    ADD_SCALAR = "add_scalar"
    ADD_HISTOGRAM = "add_histogram"
    MIXED_PLOTS = "mixed_plots"

class FeatureExtractorTypes(AbstractType):
    DEVICE_TRANS = "device_trans"

class LossTypes(AbstractType):
    # Regression
    MSE = "mse"
    MAE = "mae"
    HUBER = "huber"
    SMOOTH_L1 = "smooth_l1"

    # Classification
    CROSS_ENTROPY = "cross_entropy"
    BINARY_CROSS_ENTROPY = "binary_cross_entropy"
    BCE_WITH_LOGITS = "bce_with_logits"
    NLL = "nll"

    # Probability distributions
    KL_DIVERGENCE = "kl_divergence"
    POISSON_NLL = "poisson_nll"

    # Similarity / Metric learning
    # COSINE_EMBEDDING = "cosine_embedding"
    # TRIPLET_MARGIN = "triplet_margin"

    # Other
    HINGE_EMBEDDING = "hinge_embedding"
    # CTCLoss = "ctc_loss"

class LossReductionTypes(AbstractType):
    SUM = "sum"
    BATCH_MEAN = "batch_mean"
    MEAN = "mean"
    WEIGHTED_MEAN = "weighted_mean"

class LossWeightTypes(AbstractType):
    BASIC_MEAN = "basic_mean"

