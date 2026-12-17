"""
Perception pipeline for Aerial AI Engine.

Main entry point for the perception processing pipeline.
"""

from aerial.perception.models import ModelRegistry, get_model_registry
from aerial.perception.pipeline import PerceptionPipeline, PipelineConfig

__all__ = [
    "ModelRegistry",
    "PerceptionPipeline",
    "PipelineConfig",
    "get_model_registry",
]
