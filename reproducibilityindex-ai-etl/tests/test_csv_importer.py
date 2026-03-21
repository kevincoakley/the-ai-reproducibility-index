from __future__ import annotations

import csv
import sqlite3

import import_csv_to_sqlite
from etl.csv_importer import import_csv_directory_to_database
from etl.sqlite_db import SQLiteDatabase


def _write_csv(path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def test_imports_every_csv_file(tmp_path) -> None:
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    _write_csv(csv_dir / "venues.csv", ["name", "abbr"], [["AAAI", "AAAI"]])
    _write_csv(csv_dir / "editions.csv", ["venue", "year"], [["AAAI", "2014"]])

    db_path = tmp_path / "results.sqlite"
    database = SQLiteDatabase(db_path)
    try:
        import_csv_directory_to_database(csv_dir, database)
    finally:
        database.close()

    connection = sqlite3.connect(db_path)
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "venues" in tables
        assert "editions" in tables
        assert connection.execute("SELECT COUNT(*) FROM venues").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM editions").fetchone()[0] == 1
    finally:
        connection.close()


def test_replaces_table_on_reimport(tmp_path) -> None:
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    csv_file = csv_dir / "venues.csv"

    _write_csv(csv_file, ["name", "abbr"], [["AAAI", "AAAI"], ["ICML", "ICML"]])
    db_path = tmp_path / "results.sqlite"
    database = SQLiteDatabase(db_path)
    try:
        import_csv_directory_to_database(csv_dir, database)
    finally:
        database.close()

    _write_csv(csv_file, ["name"], [["NeurIPS"]])
    database = SQLiteDatabase(db_path)
    try:
        import_csv_directory_to_database(csv_dir, database)
    finally:
        database.close()

    connection = sqlite3.connect(db_path)
    try:
        columns = [
            row[1] for row in connection.execute("PRAGMA table_info(venues)").fetchall()
        ]
        assert columns == ["name"]
        rows = connection.execute("SELECT * FROM venues").fetchall()
        assert rows == [("NeurIPS",)]
    finally:
        connection.close()


def test_cli_import_csv_to_sqlite_main(tmp_path, monkeypatch) -> None:
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    _write_csv(csv_dir / "venues.csv", ["name"], [["AAAI"]])

    db_path = tmp_path / "cli.sqlite"
    monkeypatch.setattr(
        "sys.argv",
        [
            "import_csv_to_sqlite.py",
            "--csv-dir",
            str(csv_dir),
            "--db-path",
            str(db_path),
        ],
    )

    import_csv_to_sqlite.main()

    connection = sqlite3.connect(db_path)
    try:
        assert connection.execute("SELECT COUNT(*) FROM venues").fetchone()[0] == 1
    finally:
        connection.close()


def test_invalid_column_name_raises_value_error(tmp_path) -> None:
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    _write_csv(csv_dir / "venues.csv", ["bad-column"], [["AAAI"]])

    db_path = tmp_path / "results.sqlite"
    database = SQLiteDatabase(db_path)
    try:
        try:
            import_csv_directory_to_database(csv_dir, database)
        except ValueError as exc:
            assert "Invalid SQL identifier" in str(exc)
        else:
            raise AssertionError("Expected ValueError for invalid header.")
    finally:
        database.close()


def test_import_renames_legacy_table_and_column_names(tmp_path) -> None:
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    _write_csv(csv_dir / "conferences.csv", ["conference"], [["AAAI"]])
    _write_csv(csv_dir / "proceedings.csv", ["proceeding", "year"], [["AAAI", "2014"]])
    _write_csv(
        csv_dir / "proceedings_metrics.csv",
        ["conference", "proceeding"],
        [["AAAI", "AAAI-2014"]],
    )

    db_path = tmp_path / "results.sqlite"
    database = SQLiteDatabase(db_path)
    try:
        import_csv_directory_to_database(csv_dir, database)
    finally:
        database.close()

    connection = sqlite3.connect(db_path)
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "venues" in tables
        assert "editions" in tables
        assert "editions_reproduciblity_scores" in tables

        venues_columns = [
            row[1] for row in connection.execute("PRAGMA table_info(venues)").fetchall()
        ]
        editions_columns = [
            row[1]
            for row in connection.execute("PRAGMA table_info(editions)").fetchall()
        ]
        scores_columns = [
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(editions_reproduciblity_scores)"
            ).fetchall()
        ]
        assert venues_columns == ["venue"]
        assert editions_columns == ["venue", "year"]
        assert scores_columns == ["venue", "edition"]
    finally:
        connection.close()
