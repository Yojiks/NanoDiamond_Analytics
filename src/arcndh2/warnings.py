"""Предупреждения о качестве данных и корректной научной интерпретации."""

from __future__ import annotations

from arcndh2.models import ExperimentInput, ExperimentResults


def generate_warnings(experiment: ExperimentInput, result: ExperimentResults) -> list[str]:
    """Формирует предупреждения для интерфейса, таблиц и отчетов."""

    messages: list[str] = []
    diagnostics = experiment.diagnostics

    if experiment.morphology.solid_observed and not diagnostics.has_structural_phase_evidence():
        messages.append(
            "Имеются только морфологические признаки или неполная диагностика. "
            "Корректная формулировка: углеродная нанофаза с морфологическими "
            "признаками наноалмазоподобных структур; требуется структурно-фазовая проверка."
        )

    if diagnostics.is_sem_only():
        messages.append(
            "SEM показывает форму и размер, но не задает фазовый состав. "
            "Для проверки нужны HRTEM/SAED/XRD/Raman/XPS и при необходимости EDS/EELS."
        )

    if experiment.current_A > 150:
        messages.append(
            "Высокий ток может усиливать разложение сырья, но также повышает риск "
            "сажи, эрозии электродов и перегрева."
        )

    if experiment.current_A < 50:
        messages.append("Ток ниже 50 А может быть связан с нестабильностью дуги.")

    if experiment.gap_mm > 3.0:
        messages.append("Зазор выше 3 мм повышает риск обрыва дуги.")

    if experiment.gas_composition.H2 > 40 and experiment.gas_volume_L <= 0:
        messages.append(
            "Высокая молярная доля H2 сама по себе не равна технологическому выходу; "
            "нужны объем газа, давление, температура и энергия."
        )

    materials = f"{experiment.anode_material} {experiment.cathode_material}".lower()
    if "copper" in materials or "мед" in materials or "cu" in materials:
        messages.append(
            "Возможен перенос меди в твердый продукт. Желателен EDS/XPS-контроль примесей."
        )

    if "demo" in experiment.notes.lower() or "synthetic" in experiment.notes.lower():
        messages.append(
            "Результаты демонстрационные. Их нельзя использовать как экспериментальное "
            "подтверждение без реальных измерений."
        )

    if result.gas_composition_warning:
        messages.append("Сумма газового состава отличается от 100 %, проверьте исходные данные.")

    if result.soot_risk_score >= 70:
        messages.append(
            "Высокий расчетный риск sp2/сажевого продукта; стоит проверить Raman, XPS и TEM/HRTEM."
        )

    return _deduplicate(messages)


def _deduplicate(messages: list[str]) -> list[str]:
    """Сохраняет порядок и убирает дубликаты."""

    seen: set[str] = set()
    unique: list[str] = []
    for message in messages:
        if message not in seen:
            unique.append(message)
            seen.add(message)
    return unique
