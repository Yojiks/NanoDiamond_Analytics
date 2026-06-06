"""Экспертная оценка режимов: эвристика, не фазовое доказательство."""

from __future__ import annotations

from arcndh2.constants import FEEDSTOCK_HEAVINESS
from arcndh2.models import DiagnosticsFlags, ExperimentInput, ScoreWeights


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    """Ограничивает значение заданным интервалом."""

    return float(max(low, min(high, value)))


def _range_score(value: float, points: list[tuple[float, float]]) -> float:
    """Линейная интерполяция по контрольным точкам."""

    if value <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= value <= x1:
            if x1 == x0:
                return y1
            part = (value - x0) / (x1 - x0)
            return y0 + part * (y1 - y0)
    return points[-1][1]


def arc_stability_score(experiment: ExperimentInput) -> float:
    """Индекс устойчивости дуги по току, зазору, среде и Ar."""

    current_score = _range_score(
        experiment.current_A,
        [(0, 15), (50, 35), (80, 72), (120, 95), (150, 90), (200, 65), (260, 25)],
    )
    gap_score = _range_score(
        experiment.gap_mm,
        [(0.0, 20), (0.2, 55), (0.7, 95), (1.5, 90), (3.0, 62), (4.5, 25)],
    )
    feedstock = experiment.feedstock_type
    feedstock_bonus = 0.0
    if "kerosene" in feedstock or "керос" in feedstock:
        feedstock_bonus = 8.0 if experiment.argon_used else -12.0
    elif "mazut" in feedstock or "мазут" in feedstock:
        feedstock_bonus = -3.0
    elif "diesel" in feedstock or "диз" in feedstock:
        feedstock_bonus = 3.0

    argon_bonus = 5.0 if experiment.argon_used and experiment.argon_flow_sccm > 0 else 0.0
    score = 0.55 * current_score + 0.35 * gap_score + feedstock_bonus + argon_bonus
    if experiment.observed_arc_stability is not None:
        score = 0.75 * score + 0.25 * experiment.observed_arc_stability
    return clamp(score)


def hydrogen_score(experiment: ExperimentInput, physical: dict[str, float | None]) -> float:
    """Индекс водородообразования по доле, количеству, производительности и SEC."""

    h2_percent = experiment.gas_composition.H2
    percent_score = _range_score(h2_percent, [(0, 5), (10, 30), (25, 58), (40, 82), (55, 96)])
    amount_score = clamp((physical.get("h2_mol") or 0.0) / 0.20 * 100.0)
    productivity_score = clamp((physical.get("h2_productivity_mol_min") or 0.0) / 0.05 * 100.0)
    sec_kj = physical.get("sec_kJ_per_mol")
    if sec_kj is None:
        sec_factor = 0.8
    elif sec_kj <= 250:
        sec_factor = 1.0
    elif sec_kj <= 750:
        sec_factor = 1.0 - (sec_kj - 250) / 1000.0
    else:
        sec_factor = max(0.35, 0.75 - (sec_kj - 750) / 1800.0)
    raw = 0.55 * percent_score + 0.20 * amount_score + 0.25 * productivity_score
    return clamp(raw * sec_factor)


def carbon_nanophase_score(experiment: ExperimentInput, physical: dict[str, float | None]) -> float:
    """Индекс благоприятности для углеродной нанофазы с ND-подобными признаками."""

    morphology = experiment.morphology
    diagnostics = experiment.diagnostics
    if not morphology.solid_observed:
        return 0.0

    score = 20.0
    solid_yield = physical.get("solid_yield")
    if solid_yield is not None:
        score += clamp(solid_yield * 250.0, 0.0, 15.0)

    if morphology.particles_10_40_nm:
        score += 8.0
    if morphology.particles_40_100_nm:
        score += 16.0
    if morphology.particles_100_200_nm:
        score += 6.0
    if morphology.faceted_particles:
        score += 14.0
    if morphology.chain_aggregates:
        score += 7.0
    if morphology.spherical_soot_particles:
        score -= 18.0
    if morphology.sintering_agglomeration:
        score -= 7.0

    if diagnostics.XPS:
        score += 12.0
    if diagnostics.EELS:
        score += 12.0
    if diagnostics.XRD:
        score += 14.0
    if diagnostics.HRTEM:
        score += 14.0
    if diagnostics.SAED:
        score += 12.0
    if diagnostics.Raman:
        score += 7.0
    if diagnostics.TEM and not diagnostics.HRTEM:
        score += 4.0

    score = clamp(score)
    if diagnostics.is_sem_only():
        score = min(score, 65.0)
    if not diagnostics.has_structural_phase_evidence():
        score = min(score, 78.0)
    return clamp(score)


def soot_risk_score(experiment: ExperimentInput, physical: dict[str, float | None]) -> float:
    """Индекс риска sp2/сажевого доминирования, где 100 означает высокий риск."""

    risk = 20.0
    if experiment.current_A > 150:
        risk += (experiment.current_A - 150.0) * 0.35
    if experiment.time_s > 300:
        risk += (experiment.time_s - 300.0) / 12.0
    feedstock = experiment.feedstock_type
    risk += FEEDSTOCK_HEAVINESS.get(feedstock, 0.55) * 18.0
    solid_yield = physical.get("solid_yield")
    if solid_yield is not None and solid_yield > 0.08 and not experiment.diagnostics.has_structural_phase_evidence():
        risk += 12.0
    if experiment.morphology.spherical_soot_particles:
        risk += 25.0
    if experiment.morphology.sintering_agglomeration:
        risk += 8.0
    if experiment.gas_composition.H2 < 10:
        risk += 12.0

    if experiment.gas_composition.H2 > 40:
        risk -= 12.0
    if experiment.argon_used:
        risk -= 6.0
    if experiment.diagnostics.XPS or experiment.diagnostics.EELS:
        risk -= 8.0
    if experiment.diagnostics.HRTEM or experiment.diagnostics.SAED or experiment.diagnostics.XRD:
        risk -= 8.0
    if experiment.time_s <= 180 and experiment.current_A >= 80:
        risk -= 5.0
    return clamp(risk)


def electrode_contamination_risk(experiment: ExperimentInput) -> float:
    """Индекс риска загрязнения продуктом эрозии электродов."""

    materials = f"{experiment.anode_material} {experiment.cathode_material}".lower()
    risk = 8.0
    if "copper" in materials or "мед" in materials or "cu" in materials:
        risk += 30.0
    metal_keywords = ("steel", "iron", "nickel", "tungsten", "сталь", "желез", "никел", "вольфрам")
    if any(keyword in materials for keyword in metal_keywords):
        risk += 22.0
    if "graphite" in materials or "графит" in materials:
        risk += 10.0
    if experiment.current_A > 150:
        risk += (experiment.current_A - 150.0) * 0.25
    return clamp(risk)


def energy_efficiency_score(physical: dict[str, float | None]) -> float:
    """Чем ниже SEC, тем выше энергетический балл."""

    sec_kj = physical.get("sec_kJ_per_mol")
    if sec_kj is None:
        return 0.0
    return clamp(_range_score(sec_kj, [(0, 100), (150, 95), (300, 72), (600, 45), (1200, 20), (2500, 5)]))


def reproducibility_score(experiment: ExperimentInput, diagnostics: DiagnosticsFlags | None = None) -> float:
    """Оценка полноты данных и воспроизводимости режима."""

    diag = diagnostics or experiment.diagnostics
    score = 45.0
    if 50 <= experiment.current_A <= 200:
        score += 10.0
    if 0.2 <= experiment.gap_mm <= 3.0:
        score += 10.0
    if experiment.feedstock_mass_g and experiment.feedstock_mass_g > 0:
        score += 8.0
    if experiment.solid_mass_g is not None:
        score += 7.0
    if diag.enabled_methods():
        score += 6.0
    if diag.has_structural_phase_evidence():
        score += 10.0
    if experiment.argon_used and experiment.argon_flow_sccm <= 0:
        score -= 8.0
    return clamp(score)


def nd_likeness_index(
    arc_score: float,
    hydrogen: float,
    carbon: float,
    soot_risk: float,
    contamination_risk: float,
) -> float:
    """Индекс приоритета режима для экспериментальной проверки ND-подобной нанофазы."""

    raw = 0.20 * arc_score + 0.15 * hydrogen + 0.65 * carbon
    soot_penalty = 1.0 - 0.35 * soot_risk / 100.0
    contamination_penalty = 1.0 - 0.15 * contamination_risk / 100.0
    return clamp(raw * soot_penalty * contamination_penalty)


def overall_process_score(
    arc: float,
    hydrogen: float,
    carbon: float,
    energy: float,
    reproducibility: float,
    soot_risk: float,
    contamination_risk: float,
    weights: ScoreWeights,
) -> float:
    """Общий технологический индекс по настраиваемой взвешенной эвристике."""

    normalized = weights.normalized_main_weights()
    base = (
        normalized["arc_stability"] * arc
        + normalized["hydrogen"] * hydrogen
        + normalized["carbon_nanophase"] * carbon
        + normalized["energy_efficiency"] * energy
        + normalized["reproducibility"] * reproducibility
    )
    penalty_soot = 1.0 - weights.soot_penalty_strength * soot_risk / 100.0
    penalty_contamination = 1.0 - weights.contamination_penalty_strength * contamination_risk / 100.0
    return clamp(base * penalty_soot * penalty_contamination)


def score_experiment(
    experiment: ExperimentInput,
    physical: dict[str, float | None],
    weights: ScoreWeights | None = None,
) -> dict[str, float]:
    """Рассчитывает все экспертные индексы для одного опыта."""

    selected_weights = weights or ScoreWeights()
    arc = arc_stability_score(experiment)
    h2 = hydrogen_score(experiment, physical)
    carbon = carbon_nanophase_score(experiment, physical)
    soot = soot_risk_score(experiment, physical)
    contamination = electrode_contamination_risk(experiment)
    energy = energy_efficiency_score(physical)
    reproducibility = reproducibility_score(experiment)
    nd_index = nd_likeness_index(arc, h2, carbon, soot, contamination)
    overall = overall_process_score(
        arc,
        h2,
        carbon,
        energy,
        reproducibility,
        soot,
        contamination,
        selected_weights,
    )
    return {
        "arc_stability_score": arc,
        "hydrogen_score": h2,
        "carbon_nanophase_score": carbon,
        "soot_risk_score": soot,
        "electrode_contamination_risk": contamination,
        "energy_efficiency_score": energy,
        "reproducibility_score": reproducibility,
        "ND_Likeness_Index": nd_index,
        "overall_process_score": overall,
    }
