"""Expose the training configuration, compiled data loader, and recommendation model.

Provide the core API shared by training and evaluation entry points.
"""

from .compiled import CompiledArtifacts
from .model import SequentialRecModel
from .train_config import TrainConfig
