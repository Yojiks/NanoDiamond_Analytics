"""Pydantic-модели входных данных, результатов и оптимизации."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from arcndh2.constants import GAS_COMPONENTS, STRUCTURAL_METHODS


class GasComposition(BaseModel):
    """Молярный состав газовой смеси, мол. %."""

    H2: float = Field(default=0.0, ge=0.0)
    CH4: float = Field(default=0.0, ge=0.0)
    C2H6: float = Field(default=0.0, ge=0.0)
    C3H8: float = Field(default=0.0, ge=0.0)
    iC4H10: float = Field(default=0.0, ge=0.0)
    nC4H10: float = Field(default=0.0, ge=0.0)
    Ar: float = Field(default=0.0, ge=0.0)
    N2: float = Field(default=0.0, ge=0.0)
    O2: float = Field(default=0.0, ge=0.0)
    CO: float = Field(default=0.0, ge=0.0)
    CO2: float = Field(default=0.0, ge=0.0)

    model_config = ConfigDict(extra="forbid")

    def as_percent_dict(self) -> dict[str, float]:
        """Возвращает состав как словарь с нулевыми компонентами."""

        return {component: float(getattr(self, component)) for component in GAS_COMPONENTS}

    def total_percent(self) -> float:
        """Суммарная молярная доля в процентах."""

        return sum(self.as_percent_dict().values())


class MorphologyFlags(BaseModel):
    """Морфологические признаки твердого продукта."""

    solid_observed: bool = False
    particles_10_40_nm: bool = False
    particles_40_100_nm: bool = False
    particles_100_200_nm: bool = False
    faceted_particles: bool = False
    chain_aggregates: bool = False
    spherical_soot_particles: bool = False
    sintering_agglomeration: bool = False


class DiagnosticsFlags(BaseModel):
    """Наличие методов анализа для продукта."""

    SEM: bool = False
    TEM: bool = False
    HRTEM: bool = False
    SAED: bool = False
    XRD: bool = False
    Raman: bool = False
    XPS: bool = False
    EDS: bool = False
    EELS: bool = False
    FTIR: bool = False

    def enabled_methods(self) -> list[str]:
        """Список включенных методов."""

        return [name for name, enabled in self.model_dump().items() if enabled]

    def has_structural_phase_evidence(self) -> bool:
        """Есть ли методы, способные поддержать структурно-фазовую проверку."""

        enabled = set(self.enabled_methods())
        return bool(enabled & STRUCTURAL_METHODS)

    def is_sem_only(self) -> bool:
        """Использован только SEM без фазовой диагностики."""

        enabled = set(self.enabled_methods())
        return enabled == {"SEM"}


class ExperimentInput(BaseModel):
    """Полное описание одного режима дугового разряда."""

    experiment_id: str = "demo"
    feedstock_type: str = "diesel"
    current_A: float = Field(gt=0.0)
    voltage_V: float = Field(gt=0.0)
    time_s: float = Field(gt=0.0)
    gap_mm: float = Field(gt=0.0)
    gas_volume_L: float = Field(gt=0.0)
    gas_pressure_kPa: float = Field(default=101.325, gt=0.0)
    gas_temperature_K: float = Field(default=298.15, gt=0.0)
    gas_composition: GasComposition = Field(default_factory=GasComposition)
    feedstock_mass_g: float | None = Field(default=None, ge=0.0)
    solid_mass_g: float | None = Field(default=None, ge=0.0)
    anode_material: str = "graphite"
    cathode_material: str = "copper"
    argon_used: bool = False
    argon_flow_sccm: float = Field(default=0.0, ge=0.0)
    morphology: MorphologyFlags = Field(default_factory=MorphologyFlags)
    diagnostics: DiagnosticsFlags = Field(default_factory=DiagnosticsFlags)
    observed_arc_stability: float | None = Field(default=None, ge=0.0, le=100.0)
    notes: str = ""

    model_config = ConfigDict(extra="forbid")

    @field_validator("feedstock_type", "anode_material", "cathode_material")
    @classmethod
    def strip_text(cls, value: str) -> str:
        """Нормализует текстовые поля без жесткого ограничения справочника."""

        return value.strip().lower()


class ScoreWeights(BaseModel):
    """Настраиваемые веса экспертной формулы."""

    arc_stability: float = Field(default=0.25, ge=0.0)
    hydrogen: float = Field(default=0.25, ge=0.0)
    carbon_nanophase: float = Field(default=0.30, ge=0.0)
    energy_efficiency: float = Field(default=0.10, ge=0.0)
    reproducibility: float = Field(default=0.10, ge=0.0)
    soot_penalty_strength: float = Field(default=0.50, ge=0.0, le=1.0)
    contamination_penalty_strength: float = Field(default=0.35, ge=0.0, le=1.0)

    def normalized_main_weights(self) -> dict[str, float]:
        """Возвращает основные веса, нормированные на сумму."""

        weights = {
            "arc_stability": self.arc_stability,
            "hydrogen": self.hydrogen,
            "carbon_nanophase": self.carbon_nanophase,
            "energy_efficiency": self.energy_efficiency,
            "reproducibility": self.reproducibility,
        }
        total = sum(weights.values()) or 1.0
        return {key: value / total for key, value in weights.items()}


class ExperimentResults(BaseModel):
    """Расчетные показатели и экспертные индексы одного опыта."""

    experiment_id: str
    power_W: float
    energy_J: float
    energy_kJ: float
    gas_total_mol: float
    h2_mol: float
    h2_volume_stp_L: float
    h2_yield_mol_per_kg: float | None = None
    h2_productivity_mol_s: float
    h2_productivity_mol_min: float
    h2_productivity_L_min_stp: float
    sec_J_per_mol: float | None = None
    sec_kJ_per_mol: float | None = None
    sec_kWh_per_m3_H2: float | None = None
    sec_kWh_per_kg_H2: float | None = None
    solid_yield: float | None = None
    gas_solid_ratio: float | None = None
    gas_mass_kg: float | None = None
    gas_without_argon: dict[str, float] = Field(default_factory=dict)
    gas_composition_sum_percent: float
    gas_composition_warning: bool = False
    arc_stability_score: float
    hydrogen_score: float
    carbon_nanophase_score: float
    soot_risk_score: float
    electrode_contamination_risk: float
    energy_efficiency_score: float
    reproducibility_score: float
    ND_Likeness_Index: float
    overall_process_score: float
    warnings: list[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")

    def as_flat_dict(self) -> dict[str, Any]:
        """Плоское представление для таблиц и экспорта."""

        return self.model_dump()


class OptimizationBounds(BaseModel):
    """Диапазоны параметров для перебора и непрерывной оптимизации."""

    current_min_A: float = Field(default=50.0, gt=0.0)
    current_max_A: float = Field(default=200.0, gt=0.0)
    current_points: int = Field(default=5, ge=2)
    voltage_min_V: float = Field(default=20.0, gt=0.0)
    voltage_max_V: float = Field(default=80.0, gt=0.0)
    voltage_points: int = Field(default=4, ge=2)
    time_min_s: float = Field(default=60.0, gt=0.0)
    time_max_s: float = Field(default=600.0, gt=0.0)
    time_points: int = Field(default=4, ge=2)
    gap_min_mm: float = Field(default=0.2, gt=0.0)
    gap_max_mm: float = Field(default=3.0, gt=0.0)
    gap_points: int = Field(default=4, ge=2)
    argon_flow_min_sccm: float = Field(default=0.0, ge=0.0)
    argon_flow_max_sccm: float = Field(default=200.0, ge=0.0)
    argon_flow_points: int = Field(default=3, ge=1)
    feedstock_types: list[str] = Field(default_factory=lambda: ["diesel", "kerosene"])
    anode_materials: list[str] = Field(default_factory=lambda: ["graphite"])
    cathode_materials: list[str] = Field(default_factory=lambda: ["copper"])
    argon_options: list[bool] = Field(default_factory=lambda: [False, True])


class OptimizationResult(BaseModel):
    """Результат оптимизационного расчета."""

    rows: list[dict[str, Any]]
    objective: str = "overall_process_score"
    notes: list[str] = Field(default_factory=list)

    model_config = ConfigDict(arbitrary_types_allowed=True)
