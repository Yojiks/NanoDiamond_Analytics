from __future__ import annotations

import pandas as pd

from arcndh2.io_utils import default_experiment
from arcndh2.models import OptimizationBounds
from arcndh2.optimization import grid_search, pareto_front


def test_grid_search_returns_table() -> None:
    bounds = OptimizationBounds(
        current_min_A=80,
        current_max_A=120,
        current_points=2,
        voltage_min_V=30,
        voltage_max_V=40,
        voltage_points=2,
        time_min_s=120,
        time_max_s=180,
        time_points=2,
        gap_min_mm=0.5,
        gap_max_mm=1.0,
        gap_points=2,
        feedstock_types=["diesel"],
        anode_materials=["graphite"],
        cathode_materials=["copper"],
        argon_options=[False],
    )
    df = grid_search(bounds=bounds, base_experiment=default_experiment())
    assert len(df) == 16
    assert "overall_process_score" in df.columns
    assert df.iloc[0]["overall_process_score"] >= df.iloc[-1]["overall_process_score"]


def test_pareto_front_returns_nondominated_rows() -> None:
    df = pd.DataFrame(
        [
            {"h2_mol": 10, "sec_kJ_per_mol": 10, "ND_Likeness_Index": 80, "soot_risk_score": 20, "electrode_contamination_risk": 20},
            {"h2_mol": 8, "sec_kJ_per_mol": 20, "ND_Likeness_Index": 70, "soot_risk_score": 40, "electrode_contamination_risk": 30},
            {"h2_mol": 12, "sec_kJ_per_mol": 25, "ND_Likeness_Index": 60, "soot_risk_score": 15, "electrode_contamination_risk": 20},
        ]
    )
    front = pareto_front(df)
    assert len(front) == 2
    assert 8 not in set(front["h2_mol"])
