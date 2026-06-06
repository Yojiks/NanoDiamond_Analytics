"""Константы и справочники для расчетной модели."""

from __future__ import annotations

R_GAS = 8.314462618
MOLAR_VOLUME_STP_L_PER_MOL = 22.414
MOLAR_VOLUME_25C_L_PER_MOL = 24.465
H2_MOLAR_MASS_KG_PER_MOL = 0.00201588

MOLAR_MASSES_G_PER_MOL: dict[str, float] = {
    "H2": 2.01588,
    "CH4": 16.0425,
    "C2H6": 30.069,
    "C3H8": 44.09562,
    "iC4H10": 58.1222,
    "nC4H10": 58.1222,
    "Ar": 39.948,
    "N2": 28.0134,
    "O2": 31.9988,
    "CO": 28.0101,
    "CO2": 44.0095,
}

GAS_COMPONENTS = tuple(MOLAR_MASSES_G_PER_MOL.keys())

FEEDSTOCK_LABELS = {
    "diesel": "дизельное топливо",
    "kerosene": "керосин",
    "mazut": "мазут",
}

FEEDSTOCK_HEAVINESS = {
    "diesel": 0.55,
    "kerosene": 0.35,
    "mazut": 0.9,
}

STRUCTURAL_METHODS = {"HRTEM", "SAED", "XRD", "Raman", "XPS", "EELS"}
MICROSCOPY_METHODS = {"SEM", "TEM", "HRTEM"}

SCIENTIFIC_LIMITATION = (
    "Расчетные индексы являются экспертной эвристикой. Фазовое подтверждение "
    "углеродной нанофазы требует структурных методов анализа: HRTEM, SAED, XRD, "
    "Raman, XPS, EDS/EELS и сопоставления с экспериментальными данными."
)
