"""Grid search, differential evolution и приближенный Pareto-front."""

from __future__ import annotations

from itertools import product
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from arcndh2.calculations import calculate_experiment, experiment_result_row
from arcndh2.io_utils import default_experiment
from arcndh2.models import ExperimentInput, OptimizationBounds, OptimizationResult, ScoreWeights


def grid_search(
    bounds: OptimizationBounds | None = None,
    base_experiment: ExperimentInput | None = None,
    weights: ScoreWeights | None = None,
) -> pd.DataFrame:
    """Перебирает сетку параметров и возвращает отсортированную таблицу."""

    selected_bounds = bounds or OptimizationBounds()
    base = base_experiment or default_experiment()
    rows: list[dict[str, object]] = []

    currents = np.linspace(selected_bounds.current_min_A, selected_bounds.current_max_A, selected_bounds.current_points)
    voltages = np.linspace(selected_bounds.voltage_min_V, selected_bounds.voltage_max_V, selected_bounds.voltage_points)
    times = np.linspace(selected_bounds.time_min_s, selected_bounds.time_max_s, selected_bounds.time_points)
    gaps = np.linspace(selected_bounds.gap_min_mm, selected_bounds.gap_max_mm, selected_bounds.gap_points)
    argon_flows = np.linspace(
        selected_bounds.argon_flow_min_sccm,
        selected_bounds.argon_flow_max_sccm,
        selected_bounds.argon_flow_points,
    )

    for current, voltage, time_s, gap, feedstock, anode, cathode, argon_used in product(
        currents,
        voltages,
        times,
        gaps,
        selected_bounds.feedstock_types,
        selected_bounds.anode_materials,
        selected_bounds.cathode_materials,
        selected_bounds.argon_options,
    ):
        flows = argon_flows if argon_used else [0.0]
        for flow in flows:
            candidate = _candidate(
                base,
                current_A=float(current),
                voltage_V=float(voltage),
                time_s=float(time_s),
                gap_mm=float(gap),
                feedstock_type=feedstock,
                anode_material=anode,
                cathode_material=cathode,
                argon_used=bool(argon_used),
                argon_flow_sccm=float(flow),
            )
            result = calculate_experiment(candidate, weights=weights)
            rows.append(experiment_result_row(candidate, result))

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("overall_process_score", ascending=False).reset_index(drop=True)
    return df


def differential_evolution_optimize(
    bounds: OptimizationBounds | None = None,
    base_experiment: ExperimentInput | None = None,
    weights: ScoreWeights | None = None,
    *,
    maxiter: int = 20,
    seed: int = 42,
) -> OptimizationResult:
    """Ищет максимум overall_process_score по непрерывным переменным."""

    selected_bounds = bounds or OptimizationBounds()
    base = base_experiment or default_experiment()
    scipy_bounds = [
        (selected_bounds.current_min_A, selected_bounds.current_max_A),
        (selected_bounds.voltage_min_V, selected_bounds.voltage_max_V),
        (selected_bounds.time_min_s, selected_bounds.time_max_s),
        (selected_bounds.gap_min_mm, selected_bounds.gap_max_mm),
        (selected_bounds.argon_flow_min_sccm, selected_bounds.argon_flow_max_sccm),
    ]

    best_rows: list[dict[str, object]] = []
    categories = product(
        selected_bounds.feedstock_types,
        selected_bounds.anode_materials,
        selected_bounds.cathode_materials,
        selected_bounds.argon_options,
    )

    for feedstock, anode, cathode, argon_used in categories:

        def objective(values: np.ndarray) -> float:
            current, voltage, time_s, gap, argon_flow = values
            candidate = _candidate(
                base,
                current_A=float(current),
                voltage_V=float(voltage),
                time_s=float(time_s),
                gap_mm=float(gap),
                feedstock_type=feedstock,
                anode_material=anode,
                cathode_material=cathode,
                argon_used=bool(argon_used),
                argon_flow_sccm=float(argon_flow if argon_used else 0.0),
            )
            result = calculate_experiment(candidate, weights=weights)
            return -result.overall_process_score

        optimized = differential_evolution(objective, scipy_bounds, maxiter=maxiter, seed=seed, polish=True)
        current, voltage, time_s, gap, argon_flow = optimized.x
        candidate = _candidate(
            base,
            current_A=float(current),
            voltage_V=float(voltage),
            time_s=float(time_s),
            gap_mm=float(gap),
            feedstock_type=feedstock,
            anode_material=anode,
            cathode_material=cathode,
            argon_used=bool(argon_used),
            argon_flow_sccm=float(argon_flow if argon_used else 0.0),
        )
        result = calculate_experiment(candidate, weights=weights)
        best_rows.append(experiment_result_row(candidate, result))

    best_rows = sorted(best_rows, key=lambda row: float(row["overall_process_score"]), reverse=True)
    return OptimizationResult(rows=best_rows, objective="overall_process_score")


def pareto_front(
    df: pd.DataFrame,
    objectives: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Возвращает недоминируемые решения по заданным целям."""

    if df.empty:
        return df.copy()
    selected = objectives or {
        "h2_mol": "max",
        "sec_kJ_per_mol": "min",
        "ND_Likeness_Index": "max",
        "soot_risk_score": "min",
        "electrode_contamination_risk": "min",
    }
    available = {key: direction for key, direction in selected.items() if key in df.columns}
    values = df[list(available)].astype(float).replace([np.inf, -np.inf], np.nan)
    values = values.fillna(values.max(numeric_only=True).max() * 10.0 if not values.empty else 0.0)
    transformed = values.copy()
    for column, direction in available.items():
        if direction == "min":
            transformed[column] = -transformed[column]

    nondominated: list[bool] = []
    matrix = transformed.to_numpy()
    for idx, candidate in enumerate(matrix):
        dominates_candidate = np.all(matrix >= candidate, axis=1) & np.any(matrix > candidate, axis=1)
        dominates_candidate[idx] = False
        nondominated.append(not bool(np.any(dominates_candidate)))
    return df.loc[nondominated].reset_index(drop=True)


def top_modes(df: pd.DataFrame, metric: str, n: int = 10, ascending: bool = False) -> pd.DataFrame:
    """Топ режимов по выбранной метрике."""

    if metric not in df.columns:
        return pd.DataFrame()
    return df.sort_values(metric, ascending=ascending).head(n).reset_index(drop=True)


def compromise_modes(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Топ компромиссных режимов по общему индексу."""

    return top_modes(df, "overall_process_score", n=n, ascending=False)


def _candidate(base: ExperimentInput, **updates: object) -> ExperimentInput:
    """Создает копию опыта с измененными параметрами."""

    update = dict(updates)
    update["experiment_id"] = (
        f"opt_I{updates.get('current_A'):.1f}_U{updates.get('voltage_V'):.1f}_"
        f"t{updates.get('time_s'):.0f}_g{updates.get('gap_mm'):.2f}"
    )
    if update.get("argon_used"):
        composition = base.gas_composition.model_copy(update={"Ar": max(base.gas_composition.Ar, 5.0)})
        update["gas_composition"] = composition
    return base.model_copy(update=update)


def optimize_custom(
    objective: Callable[[ExperimentInput], float],
    bounds: OptimizationBounds | None = None,
    base_experiment: ExperimentInput | None = None,
) -> OptimizationResult:
    """Простой расширяемый перебор с пользовательской целевой функцией."""

    df = grid_search(bounds=bounds, base_experiment=base_experiment)
    rows = df.to_dict(orient="records")
    rows.sort(key=lambda row: objective(row_to_input_like(row)), reverse=True)
    return OptimizationResult(rows=rows, objective=getattr(objective, "__name__", "custom"))


def row_to_input_like(row: dict[str, object]) -> ExperimentInput:
    """Минимальное восстановление опыта из строки оптимизации."""

    base = default_experiment()
    return base.model_copy(
        update={
            "current_A": float(row.get("current_A", base.current_A)),
            "voltage_V": float(row.get("voltage_V", base.voltage_V)),
            "time_s": float(row.get("time_s", base.time_s)),
            "gap_mm": float(row.get("gap_mm", base.gap_mm)),
            "feedstock_type": str(row.get("feedstock_type", base.feedstock_type)),
            "argon_used": bool(row.get("argon_used", base.argon_used)),
            "argon_flow_sccm": float(row.get("argon_flow_sccm", base.argon_flow_sccm)),
        }
    )
