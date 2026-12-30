"""Expose the backbone interface and factory.

Share the same model selection contract between compilation and training.
"""

from models.base import BaseBackbone
from models.llm import LLMBackbone
from models.registry import build_backbone
from models.transformer import ScratchLlamaBackbone

__all__ = [
    'BaseBackbone',
    'LLMBackbone',
    'ScratchLlamaBackbone',
    'build_backbone',
]
