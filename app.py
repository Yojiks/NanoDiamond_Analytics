from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arcndh2.calculations import calculate_experiment, experiment_result_row
from arcndh2.io_utils import analyze_dataframe, default_experiment, read_table, validate_columns
from arcndh2.ml import TARGET_COLUMNS, ml_warnings, predict, train_model
from arcndh2.models import (
    DiagnosticsFlags,
    ExperimentInput,
    GasComposition,
    MorphologyFlags,
    OptimizationBounds,
    ScoreWeights,
)
from arcndh2.optimization import compromise_modes, grid_search, pareto_front, top_modes
from arcndh2.plotting import (
    feature_importance_plot,
    gas_composition_bar,
    metric_vs_current,
    pareto_plot,
    scatter_h2_nd,
    scatter_sec_nd,
)
from arcndh2.reports import generate_interpretation, generate_markdown_report


st.set_page_config(
    page_title="NanoDiamond Analytics",
    page_icon="H2",
    layout="wide",
)


def main() -> None:
    st.title("Оптимизация дугового разряда в жидких углеводородах для получения H2 и углеродной нанофазы")
    st.caption(
        "Программа выполняет расчет и экспертную оценку режимов. Фазовое подтверждение требует структурных методов анализа."
    )

    page = st.sidebar.radio(
        "Раздел",
        ["Один эксперимент", "Пакетный анализ", "Оптимизация", "ML-модель", "Отчет"],
    )
    if page == "Один эксперимент":
        single_experiment_page()
    elif page == "Пакетный анализ":
        batch_page()
    elif page == "Оптимизация":
        optimization_page()
    elif page == "ML-модель":
        ml_page()
    else:
        report_page()


def single_experiment_page() -> None:
    experiment = experiment_form(default_experiment())
    weights = weights_form()
    result = calculate_experiment(experiment, weights=weights)

    st.subheader("Расчетная таблица")
    row = experiment_result_row(experiment, result)
    st.dataframe(pd.DataFrame([row]), use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("H2, моль", f"{result.h2_mol:.4f}")
    c2.metric("H2, л н.у.", f"{result.h2_volume_stp_L:.3f}")
    c3.metric("SEC_H2, кДж/моль", _fmt(result.sec_kJ_per_mol))
    c4.metric("Overall", f"{result.overall_process_score:.1f}/100")

    st.plotly_chart(gas_composition_bar(experiment.gas_composition), use_container_width=True)

    st.subheader("Индексы")
    score_df = pd.DataFrame(
        [
            {"index": "arc_stability_score", "value": result.arc_stability_score},
            {"index": "hydrogen_score", "value": result.hydrogen_score},
            {"index": "carbon_nanophase_score", "value": result.carbon_nanophase_score},
            {"index": "ND_Likeness_Index", "value": result.ND_Likeness_Index},
            {"index": "soot_risk_score", "value": result.soot_risk_score},
            {"index": "electrode_contamination_risk", "value": result.electrode_contamination_risk},
        ]
    )
    st.bar_chart(score_df, x="index", y="value")

    st.subheader("Предупреждения")
    for message in result.warnings:
        st.warning(message)
    if not result.warnings:
        st.success("Дополнительных предупреждений нет.")

    st.subheader("Интерпретация")
    st.write(generate_interpretation(experiment, result))


def batch_page() -> None:
    uploaded = st.file_uploader("CSV или XLSX", type=["csv", "xlsx"])
    if uploaded is None:
        st.info("Можно начать с `data/sample_experiments.csv`.")
        return
    df = read_table(uploaded)
    ok, missing = validate_columns(df)
    if not ok:
        st.error(f"Не хватает колонок: {', '.join(missing)}")
        return
    result_df = analyze_dataframe(df)
    st.dataframe(result_df, use_container_width=True)
    st.download_button(
        "Скачать CSV",
        result_df.to_csv(index=False).encode("utf-8"),
        file_name="arcndh2_results.csv",
        mime="text/csv",
    )
    if len(result_df) > 1:
        st.plotly_chart(metric_vs_current(result_df, "h2_mol", "H2 vs ток"), use_container_width=True)
        st.plotly_chart(metric_vs_current(result_df, "sec_kJ_per_mol", "SEC_H2 vs ток"), use_container_width=True)
        st.plotly_chart(metric_vs_current(result_df, "ND_Likeness_Index", "ND_Likeness_Index vs ток"), use_container_width=True)
        st.plotly_chart(scatter_h2_nd(result_df), use_container_width=True)
        st.plotly_chart(scatter_sec_nd(result_df), use_container_width=True)


def optimization_page() -> None:
    base = experiment_form(default_experiment(), key_prefix="opt_base")
    bounds = bounds_form()
    if st.button("Запустить grid search", type="primary"):
        df = grid_search(bounds=bounds, base_experiment=base, weights=weights_form("opt_weights"))
        st.session_state["opt_df"] = df

    df = st.session_state.get("opt_df")
    if df is None:
        return
    st.subheader("Топ-10 по H2")
    st.dataframe(top_modes(df, "h2_mol", 10), use_container_width=True)
    st.subheader("Топ-10 по ND_Likeness_Index")
    st.dataframe(top_modes(df, "ND_Likeness_Index", 10), use_container_width=True)
    st.subheader("Компромиссные режимы")
    st.dataframe(compromise_modes(df, 10), use_container_width=True)
    front = pareto_front(df)
    st.subheader("Pareto-front")
    st.dataframe(front, use_container_width=True)
    st.plotly_chart(pareto_plot(front), use_container_width=True)
    st.plotly_chart(metric_vs_current(df, "overall_process_score", "Overall score vs ток"), use_container_width=True)


def ml_page() -> None:
    uploaded = st.file_uploader("Экспериментальная база CSV/XLSX", type=["csv", "xlsx"], key="ml_upload")
    if uploaded is None:
        df = read_table(ROOT / "data" / "sample_experiments.csv")
        st.warning("Demo mode: используется демонстрационный sample dataset.")
    else:
        df = read_table(uploaded)
    target = st.selectbox("Целевая переменная", TARGET_COLUMNS, index=3)
    model_name = st.selectbox("Модель", ["RandomForestRegressor", "GradientBoostingRegressor", "LinearRegression"])
    for message in ml_warnings(len(df)):
        st.warning(message)
    if st.button("Обучить модель", type="primary"):
        bundle = train_model(df, target=target, model_name=model_name)
        st.session_state["ml_bundle"] = bundle
        st.json(bundle["metrics"])
        if bundle["cv_r2"]:
            st.write({"cv_r2_mean": sum(bundle["cv_r2"]) / len(bundle["cv_r2"])})
        if not bundle["feature_importance"].empty:
            st.plotly_chart(feature_importance_plot(bundle["feature_importance"]), use_container_width=True)

    bundle = st.session_state.get("ml_bundle")
    if bundle is not None:
        st.subheader("Прогноз нового режима")
        new_experiment = experiment_form(default_experiment(), key_prefix="ml_pred")
        row = pd.DataFrame([experiment_result_row(new_experiment, calculate_experiment(new_experiment))])
        prediction = predict(bundle, row)
        st.metric("Прогноз", f"{prediction[0]:.3f}")


def report_page() -> None:
    experiment = experiment_form(default_experiment(), key_prefix="report")
    result = calculate_experiment(experiment)
    report = generate_markdown_report(experiment, result)
    st.download_button(
        "Скачать Markdown",
        report.encode("utf-8"),
        file_name=f"{experiment.experiment_id}_report.md",
        mime="text/markdown",
    )
    st.markdown(report)


def experiment_form(base: ExperimentInput, key_prefix: str = "single") -> ExperimentInput:
    with st.expander("Параметры режима", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        experiment_id = c1.text_input("Название опыта", value=base.experiment_id, key=f"{key_prefix}_id")
        feedstock_type = c2.selectbox(
            "Сырье",
            ["diesel", "kerosene", "mazut"],
            index=["diesel", "kerosene", "mazut"].index(base.feedstock_type)
            if base.feedstock_type in ["diesel", "kerosene", "mazut"]
            else 0,
            key=f"{key_prefix}_feedstock",
        )
        current_A = c3.number_input("Ток, А", min_value=1.0, value=float(base.current_A), key=f"{key_prefix}_current")
        voltage_V = c4.number_input("Напряжение, В", min_value=1.0, value=float(base.voltage_V), key=f"{key_prefix}_voltage")

        c1, c2, c3, c4 = st.columns(4)
        time_s = c1.number_input("Время, с", min_value=1.0, value=float(base.time_s), key=f"{key_prefix}_time")
        gap_mm = c2.number_input("Зазор, мм", min_value=0.01, value=float(base.gap_mm), key=f"{key_prefix}_gap")
        gas_volume_L = c3.number_input("Газосборник, л", min_value=0.01, value=float(base.gas_volume_L), key=f"{key_prefix}_gas_volume")
        gas_pressure_kPa = c4.number_input("Давление, кПа", min_value=0.01, value=float(base.gas_pressure_kPa), key=f"{key_prefix}_pressure")

        c1, c2, c3 = st.columns(3)
        gas_temperature_K = c1.number_input("Температура, К", min_value=1.0, value=float(base.gas_temperature_K), key=f"{key_prefix}_temperature")
        feedstock_mass_g = c2.number_input(
            "Масса сырья, г",
            min_value=0.0,
            value=float(base.feedstock_mass_g or 0.0),
            key=f"{key_prefix}_feed_mass",
        )
        solid_mass_g = c3.number_input(
            "Масса твердого продукта, г",
            min_value=0.0,
            value=float(base.solid_mass_g or 0.0),
            key=f"{key_prefix}_solid_mass",
        )

        st.markdown("#### Состав газа, мол. %")
        gas_cols = st.columns(6)
        gas = GasComposition(
            H2=gas_cols[0].number_input("H2", min_value=0.0, value=base.gas_composition.H2, key=f"{key_prefix}_H2"),
            CH4=gas_cols[1].number_input("CH4", min_value=0.0, value=base.gas_composition.CH4, key=f"{key_prefix}_CH4"),
            C2H6=gas_cols[2].number_input("C2H6", min_value=0.0, value=base.gas_composition.C2H6, key=f"{key_prefix}_C2H6"),
            C3H8=gas_cols[3].number_input("C3H8", min_value=0.0, value=base.gas_composition.C3H8, key=f"{key_prefix}_C3H8"),
            iC4H10=gas_cols[4].number_input("i-C4H10", min_value=0.0, value=base.gas_composition.iC4H10, key=f"{key_prefix}_iC4"),
            nC4H10=gas_cols[5].number_input("n-C4H10", min_value=0.0, value=base.gas_composition.nC4H10, key=f"{key_prefix}_nC4"),
            Ar=st.number_input("Ar", min_value=0.0, value=base.gas_composition.Ar, key=f"{key_prefix}_Ar"),
        )

        c1, c2, c3, c4 = st.columns(4)
        anode_material = c1.selectbox("Анод", ["graphite", "copper", "steel"], key=f"{key_prefix}_anode")
        cathode_material = c2.selectbox("Катод", ["copper", "graphite", "steel"], key=f"{key_prefix}_cathode")
        argon_used = c3.checkbox("Ar используется", value=base.argon_used, key=f"{key_prefix}_argon_used")
        argon_flow_sccm = c4.number_input("Ar, sccm", min_value=0.0, value=float(base.argon_flow_sccm), key=f"{key_prefix}_argon_flow")

        st.markdown("#### Морфология")
        m_cols = st.columns(4)
        morphology = MorphologyFlags(
            solid_observed=m_cols[0].checkbox("Осадок", value=base.morphology.solid_observed, key=f"{key_prefix}_solid"),
            particles_10_40_nm=m_cols[1].checkbox("10-40 нм", value=base.morphology.particles_10_40_nm, key=f"{key_prefix}_10_40"),
            particles_40_100_nm=m_cols[2].checkbox("40-100 нм", value=base.morphology.particles_40_100_nm, key=f"{key_prefix}_40_100"),
            particles_100_200_nm=m_cols[3].checkbox("100-200 нм", value=base.morphology.particles_100_200_nm, key=f"{key_prefix}_100_200"),
            faceted_particles=m_cols[0].checkbox("Граненые", value=base.morphology.faceted_particles, key=f"{key_prefix}_faceted"),
            chain_aggregates=m_cols[1].checkbox("Цепочки", value=base.morphology.chain_aggregates, key=f"{key_prefix}_chains"),
            spherical_soot_particles=m_cols[2].checkbox("Сферическая сажа", value=base.morphology.spherical_soot_particles, key=f"{key_prefix}_soot"),
            sintering_agglomeration=m_cols[3].checkbox("Спекание", value=base.morphology.sintering_agglomeration, key=f"{key_prefix}_sinter"),
        )

        st.markdown("#### Методы анализа")
        d_cols = st.columns(5)
        diagnostics = DiagnosticsFlags(
            SEM=d_cols[0].checkbox("SEM", value=base.diagnostics.SEM, key=f"{key_prefix}_SEM"),
            TEM=d_cols[1].checkbox("TEM", value=base.diagnostics.TEM, key=f"{key_prefix}_TEM"),
            HRTEM=d_cols[2].checkbox("HRTEM", value=base.diagnostics.HRTEM, key=f"{key_prefix}_HRTEM"),
            SAED=d_cols[3].checkbox("SAED", value=base.diagnostics.SAED, key=f"{key_prefix}_SAED"),
            XRD=d_cols[4].checkbox("XRD", value=base.diagnostics.XRD, key=f"{key_prefix}_XRD"),
            Raman=d_cols[0].checkbox("Raman", value=base.diagnostics.Raman, key=f"{key_prefix}_Raman"),
            XPS=d_cols[1].checkbox("XPS", value=base.diagnostics.XPS, key=f"{key_prefix}_XPS"),
            EDS=d_cols[2].checkbox("EDS", value=base.diagnostics.EDS, key=f"{key_prefix}_EDS"),
            EELS=d_cols[3].checkbox("EELS", value=base.diagnostics.EELS, key=f"{key_prefix}_EELS"),
            FTIR=d_cols[4].checkbox("FTIR", value=base.diagnostics.FTIR, key=f"{key_prefix}_FTIR"),
        )
        notes = st.text_area("Заметки", value=base.notes, key=f"{key_prefix}_notes")

    return ExperimentInput(
        experiment_id=experiment_id,
        feedstock_type=feedstock_type,
        current_A=current_A,
        voltage_V=voltage_V,
        time_s=time_s,
        gap_mm=gap_mm,
        gas_volume_L=gas_volume_L,
        gas_pressure_kPa=gas_pressure_kPa,
        gas_temperature_K=gas_temperature_K,
        gas_composition=gas,
        feedstock_mass_g=feedstock_mass_g,
        solid_mass_g=solid_mass_g,
        anode_material=anode_material,
        cathode_material=cathode_material,
        argon_used=argon_used,
        argon_flow_sccm=argon_flow_sccm,
        morphology=morphology,
        diagnostics=diagnostics,
        notes=notes,
    )


def bounds_form() -> OptimizationBounds:
    with st.expander("Диапазоны оптимизации", expanded=True):
        c1, c2, c3 = st.columns(3)
        current_min = c1.number_input("I min", value=50.0)
        current_max = c2.number_input("I max", value=200.0)
        current_points = c3.number_input("I points", min_value=2, value=5)
        c1, c2, c3 = st.columns(3)
        voltage_min = c1.number_input("U min", value=20.0)
        voltage_max = c2.number_input("U max", value=80.0)
        voltage_points = c3.number_input("U points", min_value=2, value=4)
        c1, c2, c3 = st.columns(3)
        time_min = c1.number_input("t min", value=60.0)
        time_max = c2.number_input("t max", value=600.0)
        time_points = c3.number_input("t points", min_value=2, value=4)
        c1, c2, c3 = st.columns(3)
        gap_min = c1.number_input("gap min", value=0.2)
        gap_max = c2.number_input("gap max", value=3.0)
        gap_points = c3.number_input("gap points", min_value=2, value=4)
        feedstocks = st.multiselect("Сырье для перебора", ["diesel", "kerosene", "mazut"], default=["diesel", "kerosene"])
        argon_options = st.multiselect("Ar", [False, True], default=[False, True])
    return OptimizationBounds(
        current_min_A=current_min,
        current_max_A=current_max,
        current_points=int(current_points),
        voltage_min_V=voltage_min,
        voltage_max_V=voltage_max,
        voltage_points=int(voltage_points),
        time_min_s=time_min,
        time_max_s=time_max,
        time_points=int(time_points),
        gap_min_mm=gap_min,
        gap_max_mm=gap_max,
        gap_points=int(gap_points),
        feedstock_types=feedstocks or ["diesel"],
        argon_options=argon_options or [False],
    )


def weights_form(key_prefix: str = "weights") -> ScoreWeights:
    with st.sidebar.expander("Веса scoring"):
        return ScoreWeights(
            arc_stability=st.number_input("arc", value=0.25, min_value=0.0, key=f"{key_prefix}_arc"),
            hydrogen=st.number_input("hydrogen", value=0.25, min_value=0.0, key=f"{key_prefix}_h2"),
            carbon_nanophase=st.number_input("carbon", value=0.30, min_value=0.0, key=f"{key_prefix}_carbon"),
            energy_efficiency=st.number_input("energy", value=0.10, min_value=0.0, key=f"{key_prefix}_energy"),
            reproducibility=st.number_input("repro", value=0.10, min_value=0.0, key=f"{key_prefix}_repro"),
        )


def _fmt(value: float | None) -> str:
    return "н/д" if value is None else f"{value:.2f}"


if __name__ == "__main__":
    main()
