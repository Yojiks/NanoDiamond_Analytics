"""Расчетный пакет arcndh2 для анализа режимов дугового разряда."""

from arcndh2.calculations import calculate_experiment
from arcndh2.models import (
    DiagnosticsFlags,
    ExperimentInput,
    ExperimentResults,
    GasComposition,
    MorphologyFlags,
    OptimizationBounds,
    OptimizationResult,
    ScoreWeights,
)

__version__ = "0.1.0"

__all__ = [
    "DiagnosticsFlags",
    "ExperimentInput",
    "ExperimentResults",
    "GasComposition",
    "MorphologyFlags",
    "OptimizationBounds",
    "OptimizationResult",
    "ScoreWeights",
    "__version__",
    "calculate_experiment",
]
