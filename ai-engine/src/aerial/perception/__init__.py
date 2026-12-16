"""
Perception pipeline for Aerial AI Engine.

Main entry point for the perception processing pipeline.
"""

from aerial.perception.pipeline import PerceptionPipeline, PipelineConfig
from aerial.perception.models import ModelRegistry, get_model_registry

__all__ = [
    "PerceptionPipeline",
    "PipelineConfig",
    "ModelRegistry",
    "get_model_registry",
]