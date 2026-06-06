from __future__ import annotations

from pathlib import Path

from arcndh2.io_utils import analyze_dataframe, read_experiments, read_table, validate_columns


def test_read_sample_csv() -> None:
    path = Path("data/sample_experiments.csv")
    df = read_table(path)
    ok, missing = validate_columns(df)
    assert ok, missing
    experiments = read_experiments(path)
    assert len(experiments) >= 5
    assert experiments[0].gas_composition.H2 == 41.5666


def test_analyze_dataframe_adds_results() -> None:
    df = read_table(Path("data/sample_experiments.csv")).head(2)
    result = analyze_dataframe(df)
    assert "h2_mol" in result.columns
    assert "ND_Likeness_Index" in result.columns
    assert len(result) == 2
