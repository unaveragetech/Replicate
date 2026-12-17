"""Replicate — self-improving code loop with a baked-in decision model
and Copperhead as the acceleration engine. See README.md."""
from .brain import DecisionModel
from .engine import Engine
from .target import load_target
__version__ = "2.0.0"
__all__ = ["DecisionModel", "Engine", "load_target", "__version__"]
