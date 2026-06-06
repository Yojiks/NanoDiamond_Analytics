"""Расчетное ядро: энергия, газовая ветвь, H2, твердый продукт."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from arcndh2.constants import (
    GAS_COMPONENTS,
    H2_MOLAR_MASS_KG_PER_MOL,
    MOLAR_MASSES_G_PER_MOL,
    MOLAR_VOLUME_STP_L_PER_MOL,
    R_GAS,
)
from arcndh2.models import ExperimentInput, ExperimentResults, GasComposition, ScoreWeights


def electrical_power(voltage_V: float, current_A: float) -> float:
    """Рассчитывает электрическую мощность P = U * I, Вт."""

    return float(voltage_V * current_A)


def supplied_energy(
    voltage_V: float | None = None,
    current_A: float | None = None,
    time_s: float | None = None,
    *,
    voltage_series: Iterable[float] | None = None,
    current_series: Iterable[float] | None = None,
    time_series: Iterable[float] | None = None,
) -> float:
    """Рассчитывает энергию по средним значениям или интегралом трапеций."""

    if voltage_series is not None or current_series is not None or time_series is not None:
        if voltage_series is None or current_series is None or time_series is None:
            raise ValueError("Для интегрального расчета нужны U(t), I(t) и t.")
        voltage = np.asarray(list(voltage_series), dtype=float)
        current = np.asarray(list(current_series), dtype=float)
        time = np.asarray(list(time_series), dtype=float)
        if not (len(voltage) == len(current) == len(time)):
            raise ValueError("Массивы U(t), I(t) и t должны иметь одинаковую длину.")
        if len(time) < 2:
            raise ValueError("Для интегрирования требуется минимум две точки.")
        return float(np.trapezoid(voltage * current, time))

    if voltage_V is None or current_A is None or time_s is None:
        raise ValueError("Для среднего расчета нужны voltage_V, current_A и time_s.")
    return float(voltage_V * current_A * time_s)


def gas_amount_mol(
    pressure_kPa: float,
    volume_L: float,
    temperature_K: float,
    gas_constant: float = R_GAS,
) -> float:
    """Количество газовой смеси по уравнению идеального газа."""

    pressure_Pa = pressure_kPa * 1000.0
    volume_m3 = volume_L / 1000.0
    return float(pressure_Pa * volume_m3 / (gas_constant * temperature_K))


def hydrogen_amount_mol(total_gas_mol: float, h2_fraction_or_percent: float) -> float:
    """Количество H2; значение больше 1 трактуется как мол. %."""

    fraction = h2_fraction_or_percent / 100.0 if h2_fraction_or_percent > 1 else h2_fraction_or_percent
    return float(total_gas_mol * fraction)


def hydrogen_volume_l(
    h2_mol: float,
    molar_volume_L_per_mol: float = MOLAR_VOLUME_STP_L_PER_MOL,
) -> float:
    """Объем H2 при выбранном молярном объеме, л."""

    return float(h2_mol * molar_volume_L_per_mol)


def hydrogen_yield_mol_per_kg(
    h2_mol: float,
    feedstock_mass_kg: float | None,
) -> tuple[float | None, str | None]:
    """Выход H2 в моль/кг; при неизвестной массе возвращает предупреждение."""

    if feedstock_mass_kg is None or feedstock_mass_kg <= 0:
        return None, "Масса сырья не задана, выход H2 на массу сырья не рассчитан."
    return float(h2_mol / feedstock_mass_kg), None


def hydrogen_productivity(
    h2_mol: float,
    time_s: float,
    molar_volume_L_per_mol: float = MOLAR_VOLUME_STP_L_PER_MOL,
) -> dict[str, float]:
    """Производительность по H2 в моль/с, моль/мин и л/мин."""

    mol_s = h2_mol / time_s
    return {
        "mol_s": float(mol_s),
        "mol_min": float(mol_s * 60.0),
        "L_min_stp": float(mol_s * 60.0 * molar_volume_L_per_mol),
    }


def sec_h2_conversions(
    energy_J: float,
    h2_mol: float,
    molar_volume_L_per_mol: float = MOLAR_VOLUME_STP_L_PER_MOL,
) -> dict[str, float | None]:
    """Удельные энергозатраты на H2 в нескольких единицах."""

    if h2_mol <= 0:
        return {
            "J_per_mol": None,
            "kJ_per_mol": None,
            "kWh_per_m3_H2": None,
            "kWh_per_kg_H2": None,
        }
    j_per_mol = energy_J / h2_mol
    molar_volume_m3 = molar_volume_L_per_mol / 1000.0
    return {
        "J_per_mol": float(j_per_mol),
        "kJ_per_mol": float(j_per_mol / 1000.0),
        "kWh_per_m3_H2": float((j_per_mol / 3_600_000.0) / molar_volume_m3),
        "kWh_per_kg_H2": float((j_per_mol / 3_600_000.0) / H2_MOLAR_MASS_KG_PER_MOL),
    }


def solid_carbon_yield(
    solid_mass_kg: float | None,
    feedstock_mass_kg: float | None,
) -> float | None:
    """Выход твердого углеродного продукта по массе сырья."""

    if solid_mass_kg is None or feedstock_mass_kg is None or feedstock_mass_kg <= 0:
        return None
    return float(solid_mass_kg / feedstock_mass_kg)


def gas_mass_from_composition(
    total_gas_mol: float,
    composition: GasComposition | dict[str, float],
) -> float:
    """Оценивает массу газовой смеси по составу и молярным массам, кг."""

    values = composition.as_percent_dict() if isinstance(composition, GasComposition) else composition
    total = sum(float(values.get(component, 0.0)) for component in GAS_COMPONENTS)
    if total <= 0:
        return 0.0
    weighted_molar_mass = sum(
        float(values.get(component, 0.0)) / total * MOLAR_MASSES_G_PER_MOL[component]
        for component in GAS_COMPONENTS
    )
    return float(total_gas_mol * weighted_molar_mass / 1000.0)


def gas_solid_ratio(gas_mass_kg: float | None, solid_mass_kg: float | None) -> float | None:
    """Соотношение газовой и твердой ветвей процесса."""

    if gas_mass_kg is None or solid_mass_kg is None or solid_mass_kg <= 0:
        return None
    return float(gas_mass_kg / solid_mass_kg)


def normalize_composition(
    composition: GasComposition | dict[str, float],
    *,
    exclude_argon: bool = False,
) -> dict[str, float]:
    """Нормирует состав до 100 %, опционально исключая Ar."""

    values = composition.as_percent_dict() if isinstance(composition, GasComposition) else dict(composition)
    if exclude_argon:
        values = {key: value for key, value in values.items() if key != "Ar"}
    total = sum(float(value) for value in values.values())
    if total <= 0:
        return {key: 0.0 for key in values}
    return {key: float(value) / total * 100.0 for key, value in values.items()}


def normalize_without_argon(composition: GasComposition | dict[str, float]) -> dict[str, float]:
    """Пересчитывает продукты разложения без учета инертного Ar."""

    return normalize_composition(composition, exclude_argon=True)


def gas_composition_sum_check(
    composition: GasComposition | dict[str, float],
    tolerance_percent: float = 2.0,
) -> tuple[float, bool, str | None]:
    """Проверяет близость суммы газового состава к 100 %."""

    values = composition.as_percent_dict() if isinstance(composition, GasComposition) else composition
    total = float(sum(values.values()))
    warning = abs(total - 100.0) > tolerance_percent
    text = None
    if warning:
        text = (
            f"Сумма газового состава равна {total:.2f} %, что выходит за допуск "
            f"{tolerance_percent:.1f} %. Нормировку следует выполнять осознанно."
        )
    return total, warning, text


def calculate_experiment(
    experiment: ExperimentInput,
    weights: ScoreWeights | None = None,
    *,
    molar_volume_L_per_mol: float = MOLAR_VOLUME_STP_L_PER_MOL,
) -> ExperimentResults:
    """Выполняет полный расчет одного опыта с экспертными индексами."""

    from arcndh2.scoring import score_experiment
    from arcndh2.warnings import generate_warnings

    power = electrical_power(experiment.voltage_V, experiment.current_A)
    energy = supplied_energy(experiment.voltage_V, experiment.current_A, experiment.time_s)
    gas_mol = gas_amount_mol(
        experiment.gas_pressure_kPa,
        experiment.gas_volume_L,
        experiment.gas_temperature_K,
    )
    h2_mol = hydrogen_amount_mol(gas_mol, experiment.gas_composition.H2)
    h2_volume = hydrogen_volume_l(h2_mol, molar_volume_L_per_mol)
    feedstock_mass_kg = (
        experiment.feedstock_mass_g / 1000.0 if experiment.feedstock_mass_g is not None else None
    )
    solid_mass_kg = experiment.solid_mass_g / 1000.0 if experiment.solid_mass_g is not None else None
    h2_yield, mass_warning = hydrogen_yield_mol_per_kg(h2_mol, feedstock_mass_kg)
    productivity = hydrogen_productivity(h2_mol, experiment.time_s, molar_volume_L_per_mol)
    sec = sec_h2_conversions(energy, h2_mol, molar_volume_L_per_mol)
    solid_yield = solid_carbon_yield(solid_mass_kg, feedstock_mass_kg)
    gas_mass = gas_mass_from_composition(gas_mol, experiment.gas_composition)
    ratio = gas_solid_ratio(gas_mass, solid_mass_kg)
    gas_without_ar = normalize_without_argon(experiment.gas_composition)
    gas_sum, gas_warning, gas_warning_text = gas_composition_sum_check(experiment.gas_composition)

    score_values = score_experiment(
        experiment=experiment,
        physical={
            "h2_mol": h2_mol,
            "h2_productivity_mol_min": productivity["mol_min"],
            "sec_kJ_per_mol": sec["kJ_per_mol"],
            "solid_yield": solid_yield,
            "gas_composition_sum_warning": gas_warning,
        },
        weights=weights or ScoreWeights(),
    )

    warnings_list = [text for text in (mass_warning, gas_warning_text) if text]
    result = ExperimentResults(
        experiment_id=experiment.experiment_id,
        power_W=power,
        energy_J=energy,
        energy_kJ=energy / 1000.0,
        gas_total_mol=gas_mol,
        h2_mol=h2_mol,
        h2_volume_stp_L=h2_volume,
        h2_yield_mol_per_kg=h2_yield,
        h2_productivity_mol_s=productivity["mol_s"],
        h2_productivity_mol_min=productivity["mol_min"],
        h2_productivity_L_min_stp=productivity["L_min_stp"],
        sec_J_per_mol=sec["J_per_mol"],
        sec_kJ_per_mol=sec["kJ_per_mol"],
        sec_kWh_per_m3_H2=sec["kWh_per_m3_H2"],
        sec_kWh_per_kg_H2=sec["kWh_per_kg_H2"],
        solid_yield=solid_yield,
        gas_solid_ratio=ratio,
        gas_mass_kg=gas_mass,
        gas_without_argon=gas_without_ar,
        gas_composition_sum_percent=gas_sum,
        gas_composition_warning=gas_warning,
        warnings=[],
        **score_values,
    )
    result.warnings = warnings_list + generate_warnings(experiment, result)
    return result


def experiment_result_row(experiment: ExperimentInput, result: ExperimentResults) -> dict[str, object]:
    """Объединяет входные и расчетные данные в одну строку таблицы."""

    row: dict[str, object] = {
        "experiment_id": experiment.experiment_id,
        "feedstock_type": experiment.feedstock_type,
        "current_A": experiment.current_A,
        "voltage_V": experiment.voltage_V,
        "time_s": experiment.time_s,
        "gap_mm": experiment.gap_mm,
        "gas_volume_L": experiment.gas_volume_L,
        "gas_pressure_kPa": experiment.gas_pressure_kPa,
        "gas_temperature_K": experiment.gas_temperature_K,
        "feedstock_mass_g": experiment.feedstock_mass_g,
        "solid_mass_g": experiment.solid_mass_g,
        "anode_material": experiment.anode_material,
        "cathode_material": experiment.cathode_material,
        "argon_used": experiment.argon_used,
        "argon_flow_sccm": experiment.argon_flow_sccm,
        "notes": experiment.notes,
    }
    row.update({f"{key}_mol_percent": value for key, value in experiment.gas_composition.as_percent_dict().items()})
    row.update(experiment.morphology.model_dump())
    row.update(experiment.diagnostics.model_dump())
    row.update(result.as_flat_dict())
    return row
