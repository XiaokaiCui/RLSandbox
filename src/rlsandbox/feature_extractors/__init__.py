from ..core.constants import FeatureExtractorTypes
from .feature_extractors import DeviceTransFE
from .configs import DeviceTransConfig

FEATURE_EXTRACTOR_REGISTRY = {
    FeatureExtractorTypes.DEVICE_TRANS: DeviceTransFE
}
