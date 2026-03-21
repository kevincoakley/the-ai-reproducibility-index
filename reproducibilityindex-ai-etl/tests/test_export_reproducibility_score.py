from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import export_reproducibility_score as exporter


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE authors_list (
            key TEXT,
            venue TEXT,
            year TEXT,
            run TEXT,
            first_name TEXT,
            last_name TEXT,
            email TEXT,
            institution TEXT,
            institution_normalized TEXT,
            department TEXT,
            city TEXT,
            country TEXT,
            first_author BOOLEAN,
            author_count INTEGER
        )
        """)
    connection.execute("""
        CREATE TABLE results (
            key TEXT,
            research_type_result BOOLEAN,
            pseudocode_result BOOLEAN,
            open_source_code_result BOOLEAN,
            open_datasets_result BOOLEAN,
            dataset_splits_result BOOLEAN,
            hardware_specification_result BOOLEAN,
            software_dependencies_result BOOLEAN,
            experiment_setup_result BOOLEAN
        )
        """)


def _insert_result(
    connection: sqlite3.Connection,
    *,
    key: str,
    research_type_result: int,
    pseudocode_result: int,
    open_source_code_result: int,
    open_datasets_result: int,
    dataset_splits_result: int,
    hardware_specification_result: int,
    software_dependencies_result: int,
    experiment_setup_result: int,
) -> None:
    connection.execute(
        """
        INSERT INTO results (
            key,
            research_type_result,
            pseudocode_result,
            open_source_code_result,
            open_datasets_result,
            dataset_splits_result,
            hardware_specification_result,
            software_dependencies_result,
            experiment_setup_result
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            key,
            research_type_result,
            pseudocode_result,
            open_source_code_result,
            open_datasets_result,
            dataset_splits_result,
            hardware_specification_result,
            software_dependencies_result,
            experiment_setup_result,
        ),
    )


def _insert_authors(
    connection: sqlite3.Connection,
    *,
    key: str,
    venue: str,
    year: str,
    author_count: int,
    countries: list[str],
    institutions: list[str] | None = None,
) -> None:
    if institutions is None:
        institutions = ["" for _ in countries]
    for index, (country, institution) in enumerate(zip(countries, institutions)):
        connection.execute(
            """
            INSERT INTO authors_list (
                key,
                venue,
                year,
                run,
                first_name,
                last_name,
                email,
                institution,
                institution_normalized,
                department,
                city,
                country,
                first_author,
                author_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                venue,
                year,
                "run_1",
                f"author_{index}",
                "last",
                "",
                institution,
                institution,
                "",
                "",
                country,
                1 if index == 0 else 0,
                author_count,
            ),
        )


def _create_test_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "results.sqlite"
    connection = sqlite3.connect(db_path)
    try:
        _create_schema(connection)

        _insert_result(
            connection,
            key="p1",
            research_type_result=0,
            pseudocode_result=1,
            open_source_code_result=1,
            open_datasets_result=1,
            dataset_splits_result=0,
            hardware_specification_result=0,
            software_dependencies_result=0,
            experiment_setup_result=1,
        )
        _insert_authors(
            connection,
            key="p1",
            venue="AAAI",
            year="2020",
            author_count=4,
            countries=["USA", "USA", "CAN", ""],
            institutions=["MIT", "MIT", "UofT", ""],
        )

        _insert_result(
            connection,
            key="p2",
            research_type_result=0,
            pseudocode_result=1,
            open_source_code_result=0,
            open_datasets_result=0,
            dataset_splits_result=0,
            hardware_specification_result=0,
            software_dependencies_result=0,
            experiment_setup_result=1,
        )
        _insert_authors(
            connection,
            key="p2",
            venue="AAAI",
            year="2021",
            author_count=2,
            countries=["USA", "MEX"],
            institutions=["MIT", "UNAM"],
        )

        _insert_result(
            connection,
            key="p3",
            research_type_result=0,
            pseudocode_result=1,
            open_source_code_result=1,
            open_datasets_result=1,
            dataset_splits_result=1,
            hardware_specification_result=1,
            software_dependencies_result=0,
            experiment_setup_result=1,
        )
        _insert_authors(
            connection,
            key="p3",
            venue="ICLR",
            year="2020",
            author_count=2,
            countries=["CAN", "CAN"],
            institutions=["UofT", "UofT"],
        )

        _insert_result(
            connection,
            key="p4",
            research_type_result=1,
            pseudocode_result=1,
            open_source_code_result=1,
            open_datasets_result=1,
            dataset_splits_result=1,
            hardware_specification_result=1,
            software_dependencies_result=1,
            experiment_setup_result=1,
        )
        _insert_authors(
            connection,
            key="p4",
            venue="ICLR",
            year="2021",
            author_count=1,
            countries=["USA"],
            institutions=["CMU"],
        )
        connection.commit()
    finally:
        connection.close()
    return db_path


def _rows_by_key(
    report: dict[str, object], key_name: str
) -> dict[str, dict[str, object]]:
    rows = report["groups"]
    assert isinstance(rows, list)
    return {str(row[key_name]): row for row in rows}


def test_generate_report_country_grouping(tmp_path: Path) -> None:
    db_path = _create_test_db(tmp_path)
    report = exporter.generate_report(db_path=db_path)

    summary = report["summary"]
    assert summary["filters"]["authors_list_column"] == "country"
    assert summary["filters"]["score"] == "documentation"
    assert summary["papers_analyzed"] == 3
    assert summary["missing_group_author_slot_fraction"] == pytest.approx(
        0.083333, rel=1e-6
    )

    groups = _rows_by_key(report, "country")
    assert set(groups) == {"USA", "CAN", "MEX"}
    assert groups["USA"]["standard_error"] == pytest.approx(1.0)
    assert groups["USA"]["ci95_lower"] == pytest.approx(2.0)
    assert groups["USA"]["ci95_upper"] == pytest.approx(4.0)
    assert groups["CAN"]["standard_error"] == pytest.approx(0.64, rel=1e-6)
    assert groups["CAN"]["ci95_lower"] == pytest.approx(4.0)
    assert groups["CAN"]["ci95_upper"] == pytest.approx(6.0)
    assert groups["MEX"]["ci95_lower"] == pytest.approx(2.0)
    assert groups["MEX"]["ci95_upper"] == pytest.approx(2.0)


def test_generate_report_reproducibility_score_mode(tmp_path: Path) -> None:
    db_path = _create_test_db(tmp_path)
    report = exporter.generate_report(db_path=db_path, score="reproducibility")

    summary = report["summary"]
    assert summary["filters"]["score"] == "reproducibility"
    groups = _rows_by_key(report, "country")

    assert groups["USA"]["total_fractional_reproducibility_score"] == pytest.approx(
        0.43
    )
    assert groups["USA"]["mean_fractional_reproducibility_score"] == pytest.approx(0.43)
    assert groups["USA"]["standard_error"] == pytest.approx(0.43)
    assert groups["USA"]["ci95_lower"] == pytest.approx(0.0)
    assert groups["USA"]["ci95_upper"] == pytest.approx(0.86)

    assert groups["CAN"]["total_fractional_reproducibility_score"] == pytest.approx(
        1.08
    )
    assert groups["CAN"]["mean_fractional_reproducibility_score"] == pytest.approx(0.86)
    assert groups["CAN"]["standard_error"] == pytest.approx(0.0)
    assert groups["CAN"]["ci95_lower"] == pytest.approx(0.86)
    assert groups["CAN"]["ci95_upper"] == pytest.approx(0.86)


def test_calculate_weighted_mean_se_ci_uses_bootstrap_interval() -> None:
    mean, standard_error, ci95_lower, ci95_upper = (
        exporter.calculate_weighted_mean_se_ci(scores=[4.0, 2.0], weights=[0.5, 0.5])
    )

    assert mean == pytest.approx(3.0)
    assert standard_error == pytest.approx(1.0)
    assert ci95_lower == pytest.approx(2.0)
    assert ci95_upper == pytest.approx(4.0)


def test_calculate_weighted_mean_se_ci_handles_single_contributing_paper() -> None:
    mean, standard_error, ci95_lower, ci95_upper = (
        exporter.calculate_weighted_mean_se_ci(
            scores=[2.0],
            weights=[0.5],
        )
    )

    assert mean == pytest.approx(2.0)
    assert standard_error == pytest.approx(0.0)
    assert ci95_lower == pytest.approx(2.0)
    assert ci95_upper == pytest.approx(2.0)


def test_generate_report_institution_grouping(tmp_path: Path) -> None:
    db_path = _create_test_db(tmp_path)
    report = exporter.generate_report(
        db_path=db_path, authors_list_column="institution_normalized"
    )

    summary = report["summary"]
    assert summary["filters"]["authors_list_column"] == "institution_normalized"
    groups = _rows_by_key(report, "institution_normalized")
    assert set(groups) == {"MIT", "UofT", "UNAM"}
    assert groups["MIT"]["contributing_papers"] == 2
    assert groups["UofT"]["contributing_papers"] == 2
    assert groups["UNAM"]["contributing_papers"] == 1


def test_generate_report_applies_optional_filters(tmp_path: Path) -> None:
    db_path = _create_test_db(tmp_path)
    venue_only = exporter.generate_report(db_path=db_path, venue="AAAI")
    year_only = exporter.generate_report(db_path=db_path, year="2020")
    both_filters = exporter.generate_report(db_path=db_path, venue="AAAI", year="2021")

    assert venue_only["summary"]["papers_analyzed"] == 2
    assert year_only["summary"]["papers_analyzed"] == 2
    assert both_filters["summary"]["papers_analyzed"] == 1


def test_generate_report_applies_min_contributing_papers_filter(tmp_path: Path) -> None:
    db_path = _create_test_db(tmp_path)
    no_exclusion = exporter.generate_report(db_path=db_path)
    min_two = exporter.generate_report(db_path=db_path, min_contributing_papers=2)
    min_three = exporter.generate_report(db_path=db_path, min_contributing_papers=3)

    assert set(_rows_by_key(no_exclusion, "country")) == {"USA", "CAN", "MEX"}
    assert set(_rows_by_key(min_two, "country")) == {"USA", "CAN"}
    assert set(_rows_by_key(min_three, "country")) == set()


def test_generate_report_rejects_invalid_arguments(tmp_path: Path) -> None:
    db_path = _create_test_db(tmp_path)
    with pytest.raises(ValueError, match="--min-contributing-papers must be >= 0"):
        exporter.generate_report(db_path=db_path, min_contributing_papers=-1)
    with pytest.raises(
        ValueError,
        match="--authors-list-column must be one of: country, institution",
    ):
        exporter.generate_report(db_path=db_path, authors_list_column="city")
    with pytest.raises(
        ValueError, match="--score must be one of: documentation, reproducibility"
    ):
        exporter.generate_report(db_path=db_path, score="unsupported")


def test_main_prints_json_to_stdout(tmp_path: Path, monkeypatch, capsys) -> None:
    db_path = _create_test_db(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        ["export_reproducibility_score.py", str(db_path), "--year", "2020"],
    )
    exporter.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["filters"]["venue"] is None
    assert payload["summary"]["filters"]["year"] == "2020"
    assert payload["summary"]["filters"]["authors_list_column"] == "country"
    assert payload["summary"]["filters"]["score"] == "documentation"


def test_main_writes_json_file_when_output_is_provided(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = _create_test_db(tmp_path)
    output_path = tmp_path / "group_scores.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "export_reproducibility_score.py",
            str(db_path),
            "--venue",
            "AAAI",
            "--authors-list-column",
            "institution_normalized",
            "--output",
            str(output_path),
        ],
    )
    exporter.main()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["summary"]["filters"]["venue"] == "AAAI"
    assert (
        payload["summary"]["filters"]["authors_list_column"] == "institution_normalized"
    )


def test_main_applies_min_contributing_papers_from_cli(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    db_path = _create_test_db(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "export_reproducibility_score.py",
            str(db_path),
            "--min-contributing-papers",
            "2",
        ],
    )
    exporter.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["filters"]["min_contributing_papers"] == 2
    assert set(_rows_by_key(payload, "country")) == {"USA", "CAN"}


def test_main_applies_reproducibility_score_from_cli(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    db_path = _create_test_db(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "export_reproducibility_score.py",
            str(db_path),
            "--score",
            "reproducibility",
        ],
    )
    exporter.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["filters"]["score"] == "reproducibility"
    rows = _rows_by_key(payload, "country")
    assert "mean_fractional_reproducibility_score" in rows["USA"]
