from .neural.model_pre import SpectralPreprocessor as FilterResampler
from .neural.model_pre import SpectralPreprocessor
from .neural.model_up import UpModel
from .neural.model_down import DownModel

__all__ = [
    "FilterResampler",          # backward-compat name
    "SpectralPreprocessor",     # new name
    "UpModel",
    "DownModel",
]
