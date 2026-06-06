from __future__ import annotations

from arcndh2.calculations import calculate_experiment
from arcndh2.io_utils import default_experiment
from arcndh2.models import DiagnosticsFlags, MorphologyFlags
from arcndh2.scoring import arc_stability_score, carbon_nanophase_score


def test_arc_stability_penalizes_too_high_current() -> None:
    base = default_experiment()
    normal = arc_stability_score(base)
    high_current = base.model_copy(update={"current_A": 230.0})
    assert arc_stability_score(high_current) < normal


def test_sem_only_caps_carbon_nanophase_score() -> None:
    experiment = default_experiment().model_copy(
        update={
            "morphology": MorphologyFlags(
                solid_observed=True,
                particles_10_40_nm=True,
                particles_40_100_nm=True,
                particles_100_200_nm=True,
                faceted_particles=True,
                chain_aggregates=True,
            ),
            "diagnostics": DiagnosticsFlags(SEM=True),
        }
    )
    score = carbon_nanophase_score(experiment, {"solid_yield": 0.2})
    assert score <= 65


def test_structural_methods_increase_carbon_score() -> None:
    base = default_experiment().model_copy(
        update={
            "morphology": MorphologyFlags(
                solid_observed=True,
                particles_40_100_nm=True,
                faceted_particles=True,
            ),
            "diagnostics": DiagnosticsFlags(SEM=True),
        }
    )
    with_phase_methods = base.model_copy(
        update={"diagnostics": DiagnosticsFlags(SEM=True, HRTEM=True, SAED=True, XRD=True, XPS=True)}
    )
    low = carbon_nanophase_score(base, {"solid_yield": 0.04})
    high = carbon_nanophase_score(with_phase_methods, {"solid_yield": 0.04})
    assert high > low


def test_warnings_include_sem_only_and_demo() -> None:
    result = calculate_experiment(default_experiment())
    joined = "\n".join(result.warnings)
    assert "SEM" in joined
    assert "демонстрационные" in joined.lower()
