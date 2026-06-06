"""Генерация научно корректных интерпретаций и Markdown-отчетов."""

from __future__ import annotations

from arcndh2.constants import SCIENTIFIC_LIMITATION
from arcndh2.models import ExperimentInput, ExperimentResults


def generate_interpretation(experiment: ExperimentInput, result: ExperimentResults) -> str:
    """Формирует краткую интерпретацию результата на русском языке."""

    phase_status = (
        "присутствует частичная структурно-фазовая диагностика"
        if experiment.diagnostics.has_structural_phase_evidence()
        else "структурно-фазовое подтверждение отсутствует"
    )
    morphology_parts: list[str] = []
    morphology = experiment.morphology
    if morphology.particles_10_40_nm:
        morphology_parts.append("частицы 10-40 нм")
    if morphology.particles_40_100_nm:
        morphology_parts.append("частицы 40-100 нм")
    if morphology.particles_100_200_nm:
        morphology_parts.append("частицы 100-200 нм")
    if morphology.faceted_particles:
        morphology_parts.append("граненая морфология")
    if morphology.chain_aggregates:
        morphology_parts.append("цепочечные агрегаты")
    if morphology.spherical_soot_particles:
        morphology_parts.append("сферические сажевые частицы")
    morphology_text = ", ".join(morphology_parts) if morphology_parts else "не заданы"

    return (
        f"При заданных параметрах разряда расчетная мощность составила "
        f"{result.power_W:.1f} Вт, подведенная энергия - {result.energy_kJ:.2f} кДж. "
        f"По данным газового состава количество водорода оценивается как "
        f"{result.h2_mol:.4f} моль, что соответствует {result.h2_volume_stp_L:.3f} л "
        f"при нормальных условиях. Доля H2 указывает на степень разложения C-H-связей, "
        f"однако технологическую эффективность следует оценивать совместно с SEC и "
        f"материальным балансом. Экспертный индекс ND_Likeness_Index составил "
        f"{result.ND_Likeness_Index:.1f}/100. Этот приоритет связан с признаками: "
        f"{morphology_text}. При этом {phase_status}; корректная интерпретация "
        f"ограничивается оценкой благоприятности режима для дальнейшей экспериментальной проверки."
    )


def recommended_methods(experiment: ExperimentInput) -> list[str]:
    """Список методов, которые желательно добавить для проверки продукта."""

    needed = ["HRTEM", "SAED", "XRD", "Raman", "XPS", "EDS/EELS"]
    enabled = set(experiment.diagnostics.enabled_methods())
    return [method for method in needed if method.split("/")[0] not in enabled and method not in enabled]


def next_step_recommendations(experiment: ExperimentInput, result: ExperimentResults) -> list[str]:
    """Практические рекомендации для следующего опыта."""

    recommendations: list[str] = []
    if result.soot_risk_score >= 60:
        recommendations.append("Снизить ток или длительность опыта и проверить влияние Ar-стабилизации.")
    if result.sec_kJ_per_mol and result.sec_kJ_per_mol > 600:
        recommendations.append("Сравнить режимы с меньшим напряжением или временем для снижения SEC_H2.")
    if not experiment.diagnostics.has_structural_phase_evidence():
        recommendations.append("Добавить структурно-фазовую диагностику перед сильными выводами о продукте.")
    if result.electrode_contamination_risk >= 45:
        recommendations.append("Проверить примеси электродного происхождения методами EDS/XPS.")
    if not recommendations:
        recommendations.append("Повторить режим не менее 3 раз и оценить воспроизводимость газового состава.")
    return recommendations


def generate_markdown_report(
    experiment: ExperimentInput,
    result: ExperimentResults,
    *,
    title: str | None = None,
    optimization_rows: list[dict[str, object]] | None = None,
) -> str:
    """Создает Markdown-отчет по одному опыту и, опционально, оптимизации."""

    lines = [
        f"# {title or 'Отчет по режиму дугового разряда'}",
        "",
        "## Ограничение интерпретации",
        SCIENTIFIC_LIMITATION,
        "",
        "## Исходные параметры",
        f"- Опыт: {experiment.experiment_id}",
        f"- Сырье: {experiment.feedstock_type}",
        f"- Ток: {experiment.current_A:.2f} А",
        f"- Напряжение: {experiment.voltage_V:.2f} В",
        f"- Время: {experiment.time_s:.1f} с",
        f"- Зазор: {experiment.gap_mm:.3f} мм",
        f"- Ar: {'да' if experiment.argon_used else 'нет'}, расход {experiment.argon_flow_sccm:.1f} sccm",
        "",
        "## Расчетные показатели",
        f"- Мощность: {result.power_W:.2f} Вт",
        f"- Энергия: {result.energy_kJ:.3f} кДж",
        f"- Газовая смесь: {result.gas_total_mol:.5f} моль",
        f"- H2: {result.h2_mol:.5f} моль, {result.h2_volume_stp_L:.3f} л",
        f"- SEC_H2: {_fmt(result.sec_kJ_per_mol)} кДж/моль",
        f"- Выход твердого продукта: {_fmt(result.solid_yield)}",
        "",
        "## Экспертные индексы",
        f"- Устойчивость дуги: {result.arc_stability_score:.1f}/100",
        f"- Водородообразование: {result.hydrogen_score:.1f}/100",
        f"- Углеродная нанофаза: {result.carbon_nanophase_score:.1f}/100",
        f"- ND_Likeness_Index: {result.ND_Likeness_Index:.1f}/100",
        f"- Риск sp2/сажи: {result.soot_risk_score:.1f}/100",
        f"- Риск загрязнения электродами: {result.electrode_contamination_risk:.1f}/100",
        f"- Общий технологический индекс: {result.overall_process_score:.1f}/100",
        "",
        "## Интерпретация",
        generate_interpretation(experiment, result),
        "",
        "## Предупреждения",
    ]
    lines.extend([f"- {message}" for message in result.warnings] or ["- Нет дополнительных предупреждений."])
    lines.extend(["", "## Рекомендации"])
    lines.extend(f"- {message}" for message in next_step_recommendations(experiment, result))
    lines.extend(["", "## Методы для дальнейшей проверки"])
    lines.extend(f"- {method}" for method in recommended_methods(experiment))

    if optimization_rows:
        lines.extend(["", "## Фрагмент таблицы оптимизации"])
        for row in optimization_rows[:10]:
            lines.append(
                "- "
                f"I={row.get('current_A')}, U={row.get('voltage_V')}, "
                f"ND={_fmt(row.get('ND_Likeness_Index'))}, "
                f"H2={_fmt(row.get('h2_mol'))}, overall={_fmt(row.get('overall_process_score'))}"
            )

    return "\n".join(lines) + "\n"


def _fmt(value: object) -> str:
    """Форматирует числа для отчетов."""

    if value is None:
        return "н/д"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)
