from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import export_edition_reproducibility_score


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE editions (
            venue TEXT,
            year TEXT
        )
        """)
    connection.execute("""
        CREATE TABLE results (
            key TEXT,
            pseudocode_result BOOLEAN,
            open_source_code_result BOOLEAN,
            open_datasets_result BOOLEAN,
            dataset_splits_result BOOLEAN,
            hardware_specification_result BOOLEAN,
            software_dependencies_result BOOLEAN,
            experiment_setup_result BOOLEAN,
            research_type_result BOOLEAN,
            affiliation_result INTEGER,
            venue TEXT,
            year TEXT
        )
        """)


def _insert_result(
    connection: sqlite3.Connection,
    *,
    key: str,
    pseudocode: int,
    code: int,
    datasets: int,
    splits: int,
    hardware: int,
    software: int,
    setup: int,
    research_type: int,
    affiliation: int,
    venue: str,
    year: str,
) -> None:
    connection.execute(
        """
        INSERT INTO results (
            key,
            pseudocode_result,
            open_source_code_result,
            open_datasets_result,
            dataset_splits_result,
            hardware_specification_result,
            software_dependencies_result,
            experiment_setup_result,
            research_type_result,
            affiliation_result,
            venue,
            year
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            key,
            pseudocode,
            code,
            datasets,
            splits,
            hardware,
            software,
            setup,
            research_type,
            affiliation,
            venue,
            year,
        ),
    )


def test_write_metrics_csv_generates_requested_values(tmp_path: Path) -> None:
    db_path = tmp_path / "results.sqlite"
    output_path = tmp_path / "metrics.csv"

    connection = sqlite3.connect(db_path)
    try:
        _create_schema(connection)
        connection.execute(
            "INSERT INTO editions (venue, year) VALUES (?, ?)", ("AAAI", "2014")
        )
        connection.execute(
            "INSERT INTO editions (venue, year) VALUES (?, ?)", ("ICLR", "2014")
        )

        _insert_result(
            connection,
            key="paper_1",
            pseudocode=1,
            code=1,
            datasets=1,
            splits=0,
            hardware=1,
            software=1,
            setup=0,
            research_type=0,
            affiliation=2,
            venue="AAAI",
            year="2014",
        )
        _insert_result(
            connection,
            key="paper_2",
            pseudocode=0,
            code=0,
            datasets=1,
            splits=1,
            hardware=0,
            software=1,
            setup=1,
            research_type=1,
            affiliation=0,
            venue="AAAI",
            year="2014",
        )
        _insert_result(
            connection,
            key="paper_3",
            pseudocode=1,
            code=0,
            datasets=0,
            splits=0,
            hardware=0,
            software=0,
            setup=1,
            research_type=0,
            affiliation=1,
            venue="AAAI",
            year="2014",
        )
        connection.commit()
    finally:
        connection.close()

    export_edition_reproducibility_score.write_metrics_csv(
        db_path=db_path, output_path=output_path
    )

    with output_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows[0]["venue"] == "AAAI"
    assert rows[0]["year"] == "2014"
    assert rows[0]["number_papers"] == "3"
    assert float(rows[0]["reproducibility_score"]) == 0.43
    assert int(rows[0]["number_empirical_papers"]) == 2
    assert int(rows[0]["number_empirical_papers_with_data_without_code"]) == 0
    assert int(rows[0]["number_empirical_papers_with_data_with_code"]) == 1
    assert int(rows[0]["number_empirical_papers_without_data"]) == 1
    assert int(rows[0]["number_empirical_papers_with_industry"]) == 2
    assert int(rows[0]["number_empirical_papers_with_pseudocode"]) == 2
    assert int(rows[0]["number_empirical_papers_with_open_source_code"]) == 1
    assert int(rows[0]["number_empirical_papers_with_open_datasets"]) == 1
    assert int(rows[0]["number_empirical_papers_with_dataset_splits"]) == 0
    assert int(rows[0]["number_empirical_papers_with_hardware_specification"]) == 1
    assert int(rows[0]["number_empirical_papers_with_software_dependencies"]) == 1
    assert int(rows[0]["number_empirical_papers_with_experiment_setup"]) == 1

    assert float(rows[0]["documentation_global_mean"]) == 3.5
    assert float(rows[0]["documentation_global_median"]) == 3.5
    assert float(rows[0]["documentation_other_mean"]) == 2.5
    assert float(rows[0]["documentation_dataset_mean"]) == 0.5
    assert float(rows[0]["documentation_code_mean"]) == 0.5
    assert float(rows[0]["percent_empirical"]) == 66.67
    assert float(rows[0]["percent_empirical_industry"]) == 100.0
    assert float(rows[0]["percent_empirical_pseudocode"]) == 100.0
    assert float(rows[0]["percent_empirical_open_source_code"]) == 50.0
    assert float(rows[0]["percent_empirical_open_datasets"]) == 50.0
    assert float(rows[0]["percent_empirical_dataset_splits"]) == 0.0
    assert float(rows[0]["percent_empirical_hardware_specification"]) == 50.0
    assert float(rows[0]["percent_empirical_software_dependencies"]) == 50.0
    assert float(rows[0]["percent_empirical_experiment_setup"]) == 50.0

    assert rows[1]["venue"] == "ICLR"
    assert rows[1]["year"] == "2014"
    assert rows[1]["number_papers"] == "0"
    assert float(rows[1]["reproducibility_score"]) == 0.0
    assert int(rows[1]["number_empirical_papers"]) == 0
    assert int(rows[1]["number_empirical_papers_with_data_without_code"]) == 0
    assert int(rows[1]["number_empirical_papers_with_data_with_code"]) == 0
    assert int(rows[1]["number_empirical_papers_without_data"]) == 0
    assert int(rows[1]["number_empirical_papers_with_industry"]) == 0
    assert int(rows[1]["number_empirical_papers_with_pseudocode"]) == 0
    assert int(rows[1]["number_empirical_papers_with_open_source_code"]) == 0
    assert int(rows[1]["number_empirical_papers_with_open_datasets"]) == 0
    assert int(rows[1]["number_empirical_papers_with_dataset_splits"]) == 0
    assert int(rows[1]["number_empirical_papers_with_hardware_specification"]) == 0
    assert int(rows[1]["number_empirical_papers_with_software_dependencies"]) == 0
    assert int(rows[1]["number_empirical_papers_with_experiment_setup"]) == 0
    assert float(rows[1]["documentation_global_mean"]) == 0.0
    assert float(rows[1]["documentation_global_median"]) == 0.0
    assert float(rows[1]["documentation_other_mean"]) == 0.0
    assert float(rows[1]["documentation_dataset_mean"]) == 0.0
    assert float(rows[1]["documentation_code_mean"]) == 0.0
    assert float(rows[1]["percent_empirical"]) == 0.0
    assert float(rows[1]["percent_empirical_industry"]) == 0.0
    assert float(rows[1]["percent_empirical_pseudocode"]) == 0.0
    assert float(rows[1]["percent_empirical_open_source_code"]) == 0.0
    assert float(rows[1]["percent_empirical_open_datasets"]) == 0.0
    assert float(rows[1]["percent_empirical_dataset_splits"]) == 0.0
    assert float(rows[1]["percent_empirical_hardware_specification"]) == 0.0
    assert float(rows[1]["percent_empirical_software_dependencies"]) == 0.0
    assert float(rows[1]["percent_empirical_experiment_setup"]) == 0.0


def test_cli_writes_output_file(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "results.sqlite"
    output_path = tmp_path / "metrics.csv"

    connection = sqlite3.connect(db_path)
    try:
        _create_schema(connection)
        connection.execute(
            "INSERT INTO editions (venue, year) VALUES (?, ?)", ("AAAI", "2014")
        )
        connection.commit()
    finally:
        connection.close()

    monkeypatch.setattr(
        "sys.argv",
        [
            "export_edition_reproducibility_score.py",
            str(db_path),
            "--output",
            str(output_path),
        ],
    )

    export_edition_reproducibility_score.main()

    with output_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)

    assert header == [
        "venue",
        "year",
        "number_papers",
        "reproducibility_score",
        "number_empirical_papers",
        "number_empirical_papers_with_data_without_code",
        "number_empirical_papers_with_data_with_code",
        "number_empirical_papers_without_data",
        "number_empirical_papers_with_industry",
        "number_empirical_papers_with_pseudocode",
        "number_empirical_papers_with_open_source_code",
        "number_empirical_papers_with_open_datasets",
        "number_empirical_papers_with_dataset_splits",
        "number_empirical_papers_with_hardware_specification",
        "number_empirical_papers_with_software_dependencies",
        "number_empirical_papers_with_experiment_setup",
        "documentation_global_mean",
        "documentation_global_median",
        "documentation_other_mean",
        "documentation_dataset_mean",
        "documentation_code_mean",
        "percent_empirical",
        "percent_empirical_industry",
        "percent_empirical_pseudocode",
        "percent_empirical_open_source_code",
        "percent_empirical_open_datasets",
        "percent_empirical_dataset_splits",
        "percent_empirical_hardware_specification",
        "percent_empirical_software_dependencies",
        "percent_empirical_experiment_setup",
    ]
