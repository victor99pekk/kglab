"""Source-only model experiments, excluded from the distribution.

The example inference tools have no checkpoint loaders yet. Only import a
tool explicitly when developing it, so placeholders stay out of the registry.
"""

from kglab.models.registry import ModelRegistry

__all__ = ["ModelRegistry"]
