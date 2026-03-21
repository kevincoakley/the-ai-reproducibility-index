from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import export_paper_stats


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE results (
            key TEXT,
            venue TEXT,
            year TEXT
        )
        """)


def _insert_result(
    connection: sqlite3.Connection, *, key: str, venue: str, year: str
) -> None:
    connection.execute(
        "INSERT INTO results (key, venue, year) VALUES (?, ?, ?)",
        (key, venue, year),
    )


def test_write_paper_stats_creates_expected_files(tmp_path: Path) -> None:
    db_path = tmp_path / "results.sqlite"
    output_dir = tmp_path / "exports"

    connection = sqlite3.connect(db_path)
    try:
        _create_schema(connection)
        _insert_result(connection, key="p1", venue="AAAI", year="2024")
        _insert_result(connection, key="p2", venue="AAAI", year="2025")
        _insert_result(connection, key="p3", venue="ICLR", year="2025")
        _insert_result(connection, key="p4", venue="TMLR", year="2025")
        connection.commit()
    finally:
        connection.close()

    export_paper_stats.write_paper_stats(db_path=db_path, output_dir=output_dir)

    with (output_dir / "year_stats.csv").open("r", encoding="utf-8", newline="") as f:
        year_rows = list(csv.DictReader(f))

    with (output_dir / "venue_stats.csv").open("r", encoding="utf-8", newline="") as f:
        venue_rows = list(csv.DictReader(f))

    assert year_rows == [
        {"year": "2024", "total": "1"},
        {"year": "2025", "total": "3"},
    ]
    assert venue_rows == [
        {"venue": "AAAI", "total": "2"},
        {"venue": "ICLR", "total": "1"},
        {"venue": "TMLR", "total": "1"},
    ]


def test_cli_writes_csvs_to_default_output_dir(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "results.sqlite"

    connection = sqlite3.connect(db_path)
    try:
        _create_schema(connection)
        _insert_result(connection, key="p1", venue="AAAI", year="2024")
        connection.commit()
    finally:
        connection.close()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        ["export_paper_stats.py", str(db_path)],
    )

    export_paper_stats.main()

    year_stats_path = tmp_path / "csv" / "year_stats.csv"
    venue_stats_path = tmp_path / "csv" / "venue_stats.csv"

    assert year_stats_path.exists()
    assert venue_stats_path.exists()

    with year_stats_path.open("r", encoding="utf-8", newline="") as f:
        year_rows = list(csv.DictReader(f))

    with venue_stats_path.open("r", encoding="utf-8", newline="") as f:
        venue_rows = list(csv.DictReader(f))

    assert year_rows == [{"year": "2024", "total": "1"}]
    assert venue_rows == [{"venue": "AAAI", "total": "1"}]
