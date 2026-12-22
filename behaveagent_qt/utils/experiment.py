"""Compatibility import for the UI-neutral experiment manager.

New code should import :class:`core.experiments.ExperimentManager` directly.
"""

from core.experiments import ExperimentManager

__all__ = ["ExperimentManager"]
