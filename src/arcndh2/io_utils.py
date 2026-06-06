"""Ввод, вывод и преобразование таблиц экспериментов."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

import pandas as pd

from arcndh2.calculations import calculate_experiment, experiment_result_row
from arcndh2.models import DiagnosticsFlags, ExperimentInput, GasComposition, MorphologyFlags

SAMPLE_COLUMNS = [
    "experiment_id",
    "feedstock_type",
    "current_A",
    "voltage_V",
    "time_s",
    "gap_mm",
    "gas_volume_L",
    "gas_pressure_kPa",
    "gas_temperature_K",
    "H2_mol_percent",
    "CH4_mol_percent",
    "C2H6_mol_percent",
    "C3H8_mol_percent",
    "iC4H10_mol_percent",
    "nC4H10_mol_percent",
    "Ar_mol_percent",
    "feedstock_mass_g",
    "solid_mass_g",
    "anode_material",
    "cathode_material",
    "argon_used",
    "argon_flow_sccm",
    "solid_observed",
    "particles_10_40_nm",
    "particles_40_100_nm",
    "particles_100_200_nm",
    "faceted_particles",
    "chain_aggregates",
    "spherical_soot_particles",
    "SEM",
    "TEM",
    "HRTEM",
    "SAED",
    "XRD",
    "Raman",
    "XPS",
    "EDS",
    "EELS",
    "FTIR",
    "notes",
]


def read_table(path_or_buffer: str | Path | IO[bytes] | IO[str]) -> pd.DataFrame:
    """Читает CSV, XLSX или JSON в DataFrame."""

    suffix = _suffix(path_or_buffer)
    if suffix == ".xlsx":
        return pd.read_excel(path_or_buffer)
    if suffix == ".json":
        return pd.read_json(path_or_buffer)
    return pd.read_csv(path_or_buffer)


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    """Сохраняет таблицу в CSV, XLSX или JSON по расширению."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".xlsx":
        df.to_excel(target, index=False)
    elif target.suffix.lower() == ".json":
        df.to_json(target, orient="records", force_ascii=False, indent=2)
    else:
        df.to_csv(target, index=False)


def validate_columns(df: pd.DataFrame, required: list[str] | None = None) -> tuple[bool, list[str]]:
    """Проверяет наличие обязательных колонок."""

    needed = required or [
        "experiment_id",
        "feedstock_type",
        "current_A",
        "voltage_V",
        "time_s",
        "gap_mm",
        "gas_volume_L",
        "gas_pressure_kPa",
        "gas_temperature_K",
        "H2_mol_percent",
    ]
    missing = [column for column in needed if column not in df.columns]
    return not missing, missing


def dataframe_to_experiments(df: pd.DataFrame) -> list[ExperimentInput]:
    """Преобразует строки DataFrame в Pydantic-модели опыта."""

    experiments: list[ExperimentInput] = []
    for _, row in df.iterrows():
        experiments.append(row_to_experiment(row.to_dict()))
    return experiments


def row_to_experiment(row: dict[str, Any]) -> ExperimentInput:
    """Преобразует одну строку таблицы во входную модель."""

    gas = GasComposition(
        H2=_num(row.get("H2_mol_percent")),
        CH4=_num(row.get("CH4_mol_percent")),
        C2H6=_num(row.get("C2H6_mol_percent")),
        C3H8=_num(row.get("C3H8_mol_percent")),
        iC4H10=_num(row.get("iC4H10_mol_percent")),
        nC4H10=_num(row.get("nC4H10_mol_percent")),
        Ar=_num(row.get("Ar_mol_percent")),
        N2=_num(row.get("N2_mol_percent")),
        O2=_num(row.get("O2_mol_percent")),
        CO=_num(row.get("CO_mol_percent")),
        CO2=_num(row.get("CO2_mol_percent")),
    )
    morphology = MorphologyFlags(
        solid_observed=_bool(row.get("solid_observed")),
        particles_10_40_nm=_bool(row.get("particles_10_40_nm")),
        particles_40_100_nm=_bool(row.get("particles_40_100_nm")),
        particles_100_200_nm=_bool(row.get("particles_100_200_nm")),
        faceted_particles=_bool(row.get("faceted_particles")),
        chain_aggregates=_bool(row.get("chain_aggregates")),
        spherical_soot_particles=_bool(row.get("spherical_soot_particles")),
        sintering_agglomeration=_bool(row.get("sintering_agglomeration")),
    )
    diagnostics = DiagnosticsFlags(
        SEM=_bool(row.get("SEM")),
        TEM=_bool(row.get("TEM")),
        HRTEM=_bool(row.get("HRTEM")),
        SAED=_bool(row.get("SAED")),
        XRD=_bool(row.get("XRD")),
        Raman=_bool(row.get("Raman")),
        XPS=_bool(row.get("XPS")),
        EDS=_bool(row.get("EDS")),
        EELS=_bool(row.get("EELS")),
        FTIR=_bool(row.get("FTIR")),
    )
    return ExperimentInput(
        experiment_id=str(row.get("experiment_id") or "experiment"),
        feedstock_type=str(row.get("feedstock_type") or "diesel"),
        current_A=_num(row.get("current_A"), default=120.0),
        voltage_V=_num(row.get("voltage_V"), default=45.0),
        time_s=_num(row.get("time_s"), default=300.0),
        gap_mm=_num(row.get("gap_mm"), default=1.0),
        gas_volume_L=_num(row.get("gas_volume_L"), default=10.0),
        gas_pressure_kPa=_num(row.get("gas_pressure_kPa"), default=101.325),
        gas_temperature_K=_num(row.get("gas_temperature_K"), default=298.15),
        gas_composition=gas,
        feedstock_mass_g=_optional_num(row.get("feedstock_mass_g")),
        solid_mass_g=_optional_num(row.get("solid_mass_g")),
        anode_material=str(row.get("anode_material") or "graphite"),
        cathode_material=str(row.get("cathode_material") or "copper"),
        argon_used=_bool(row.get("argon_used")),
        argon_flow_sccm=_num(row.get("argon_flow_sccm")),
        morphology=morphology,
        diagnostics=diagnostics,
        notes=str(row.get("notes") or ""),
    )


def analyze_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Рассчитывает показатели для всех строк таблицы."""

    rows = []
    for experiment in dataframe_to_experiments(df):
        result = calculate_experiment(experiment)
        rows.append(experiment_result_row(experiment, result))
    return pd.DataFrame(rows)


def read_experiments(path_or_buffer: str | Path | IO[bytes] | IO[str]) -> list[ExperimentInput]:
    """Читает файл и возвращает список опытов."""

    return dataframe_to_experiments(read_table(path_or_buffer))


def default_experiment() -> ExperimentInput:
    """Базовый демонстрационный режим с дизельным топливом."""

    return ExperimentInput(
        experiment_id="diesel_120A_demo",
        feedstock_type="diesel",
        current_A=120.0,
        voltage_V=45.0,
        time_s=300.0,
        gap_mm=1.0,
        gas_volume_L=10.0,
        gas_pressure_kPa=101.325,
        gas_temperature_K=298.15,
        gas_composition=GasComposition(
            H2=41.5666,
            CH4=17.2287,
            C2H6=33.9529,
            C3H8=6.0563,
            iC4H10=0.0632,
            nC4H10=0.2085,
        ),
        feedstock_mass_g=100.0,
        solid_mass_g=4.0,
        anode_material="graphite",
        cathode_material="copper",
        argon_used=False,
        morphology=MorphologyFlags(solid_observed=True, chain_aggregates=True),
        diagnostics=DiagnosticsFlags(SEM=True),
        notes="demo/synthetic baseline",
    )


def _suffix(path_or_buffer: str | Path | IO[bytes] | IO[str]) -> str:
    name = getattr(path_or_buffer, "name", "")
    return Path(str(path_or_buffer if isinstance(path_or_buffer, (str, Path)) else name)).suffix.lower()


def _num(value: Any, default: float = 0.0) -> float:
    if value is None or pd.isna(value):
        return float(default)
    return float(value)


def _optional_num(value: Any) -> float | None:
    if value is None or pd.isna(value) or value == "":
        return None
    return float(value)


def _bool(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "да", "истина"}
