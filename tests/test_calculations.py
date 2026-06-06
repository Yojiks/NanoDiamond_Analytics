from __future__ import annotations

import math

from arcndh2.calculations import (
    calculate_experiment,
    electrical_power,
    gas_amount_mol,
    gas_composition_sum_check,
    hydrogen_amount_mol,
    hydrogen_yield_mol_per_kg,
    normalize_without_argon,
    sec_h2_conversions,
    supplied_energy,
)
from arcndh2.io_utils import default_experiment
from arcndh2.models import GasComposition


def test_power_and_energy_from_average_values() -> None:
    assert electrical_power(45, 120) == 5400
    assert supplied_energy(45, 120, 300) == 1_620_000


def test_energy_from_time_series_trapezoid() -> None:
    energy = supplied_energy(
        voltage_series=[10, 20, 10],
        current_series=[2, 2, 2],
        time_series=[0, 1, 2],
    )
    assert energy == 60


def test_gas_and_hydrogen_amount() -> None:
    n_gas = gas_amount_mol(101.325, 10, 298.15)
    assert math.isclose(n_gas, 0.4088, rel_tol=2e-3)
    n_h2 = hydrogen_amount_mol(n_gas, 41.5666)
    assert math.isclose(n_h2, n_gas * 0.415666, rel_tol=1e-9)


def test_hydrogen_yield_missing_mass_returns_warning() -> None:
    value, warning = hydrogen_yield_mol_per_kg(0.1, None)
    assert value is None
    assert warning and "Масса сырья" in warning


def test_sec_unit_conversions() -> None:
    sec = sec_h2_conversions(3600, 1)
    assert sec["J_per_mol"] == 3600
    assert sec["kJ_per_mol"] == 3.6
    assert sec["kWh_per_m3_H2"] is not None
    assert sec["kWh_per_kg_H2"] is not None


def test_normalize_without_argon_and_sum_warning() -> None:
    composition = GasComposition(H2=40, CH4=40, Ar=20)
    normalized = normalize_without_argon(composition)
    assert math.isclose(normalized["H2"], 50.0)
    total, warning, text = gas_composition_sum_check(GasComposition(H2=40, CH4=40))
    assert total == 80
    assert warning is True
    assert text is not None


def test_calculate_experiment_returns_expected_core_metrics() -> None:
    experiment = default_experiment()
    result = calculate_experiment(experiment)
    assert result.power_W == 5400
    assert result.energy_kJ == 1620
    assert result.h2_mol > 0
    assert result.sec_kJ_per_mol is not None
    assert 0 <= result.ND_Likeness_Index <= 100
    assert result.gas_without_argon["Ar"] == 0 if "Ar" in result.gas_without_argon else True
