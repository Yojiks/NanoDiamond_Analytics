"""Plotly-графики для интерфейса и Matplotlib-графики для отчетов."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from arcndh2.models import GasComposition


def gas_composition_bar(composition: GasComposition | dict[str, float]) -> go.Figure:
    """Столбчатая диаграмма состава газа."""

    data = composition.as_percent_dict() if isinstance(composition, GasComposition) else composition
    df = pd.DataFrame({"component": list(data.keys()), "mol_percent": list(data.values())})
    fig = px.bar(df, x="component", y="mol_percent", labels={"mol_percent": "мол. %", "component": "компонент"})
    fig.update_layout(title="Состав газовой смеси", template="plotly_white")
    return fig


def metric_vs_current(df: pd.DataFrame, metric: str, title: str | None = None) -> go.Figure:
    """Линейный/точечный график метрики от тока."""

    fig = px.scatter(
        df,
        x="current_A",
        y=metric,
        color="feedstock_type" if "feedstock_type" in df.columns else None,
        trendline="lowess" if len(df) > 5 else None,
        labels={"current_A": "Ток, А", metric: metric},
        title=title or f"{metric} vs ток",
    )
    fig.update_layout(template="plotly_white")
    return fig


def scatter_h2_nd(df: pd.DataFrame) -> go.Figure:
    """Scatter: H2 output vs ND_Likeness_Index."""

    fig = px.scatter(
        df,
        x="h2_mol",
        y="ND_Likeness_Index",
        color="soot_risk_score" if "soot_risk_score" in df.columns else None,
        hover_data=["current_A", "voltage_V", "time_s", "gap_mm"],
        labels={"h2_mol": "H2, моль", "ND_Likeness_Index": "ND_Likeness_Index"},
        title="H2 output vs ND_Likeness_Index",
    )
    fig.update_layout(template="plotly_white")
    return fig


def scatter_sec_nd(df: pd.DataFrame) -> go.Figure:
    """Scatter: SEC_H2 vs ND_Likeness_Index."""

    fig = px.scatter(
        df,
        x="sec_kJ_per_mol",
        y="ND_Likeness_Index",
        color="overall_process_score" if "overall_process_score" in df.columns else None,
        labels={"sec_kJ_per_mol": "SEC_H2, кДж/моль", "ND_Likeness_Index": "ND_Likeness_Index"},
        title="SEC_H2 vs ND_Likeness_Index",
    )
    fig.update_layout(template="plotly_white")
    return fig


def pareto_plot(df: pd.DataFrame) -> go.Figure:
    """График Pareto-front в координатах H2 - ND."""

    fig = px.scatter(
        df,
        x="h2_mol",
        y="ND_Likeness_Index",
        size="overall_process_score" if "overall_process_score" in df.columns else None,
        color="sec_kJ_per_mol" if "sec_kJ_per_mol" in df.columns else None,
        hover_data=["current_A", "gap_mm", "soot_risk_score"],
        title="Pareto-front",
    )
    fig.update_layout(template="plotly_white")
    return fig


def feature_importance_plot(df: pd.DataFrame) -> go.Figure:
    """Plotly-график feature importance."""

    fig = px.bar(
        df.head(20),
        x="importance",
        y="feature",
        orientation="h",
        labels={"importance": "важность", "feature": "признак"},
        title="Feature importance",
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(template="plotly_white")
    return fig


def save_static_metric_plot(df: pd.DataFrame, metric: str, path: str | Path) -> Path:
    """Сохраняет статичный Matplotlib-график метрики от тока."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(df["current_A"], df[metric], s=28)
    ax.set_xlabel("Ток, А")
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return target
