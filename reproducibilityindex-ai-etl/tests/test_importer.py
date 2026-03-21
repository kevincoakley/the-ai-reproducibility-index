from __future__ import annotations

import json
import sqlite3

import import_runs_to_sqlite
from etl.importer import import_runs_to_database
from etl.sqlite_db import SQLiteDatabase


def _write_json(path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_import_creates_expected_tables_and_data(tmp_path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "20250715"
    run_dir.mkdir(parents=True)

    payload = {
        "paper_a": {
            "research_type": {"result": 1, "paper_text": "rt"},
            "affiliation": {"result": 2, "paper_text": "aff"},
            "pseudocode": {"result": 0, "paper_text": "pseudo"},
            "open_source_code": {"result": 1, "paper_text": "code"},
            "open_datasets": {"result": 0, "paper_text": "datasets"},
            "dataset_splits": {"result": 1, "paper_text": "splits"},
            "hardware_specification": {"result": 0, "paper_text": "hardware"},
            "software_dependencies": {"result": 1, "paper_text": "software"},
            "experiment_setup": {"result": 1, "paper_text": "setup"},
            "title": "Example title",
            "authors": "A. Author",
            "pdf_url": "https://example.com/a.pdf",
            "authors_list": [
                {
                    "first_name": "Alice",
                    "last_name": "Author",
                    "email": "alice@example.com",
                    "institution": "Example University",
                    "department": "CS",
                    "city": "Boston",
                    "country": "USA",
                    "frist_author": 1,
                },
                {
                    "first_name": "Bob",
                    "last_name": "Writer",
                    "email": "bob@example.com",
                    "institution": "Example Labs",
                    "department": "AI",
                    "city": "Seattle",
                    "country": "USA",
                    "frist_author": 0,
                },
            ],
            "ignored": "value",
        },
        "model": "gpt-test",
        "prompt": "prompt text",
        "questions": "question text",
        "temperature": 0.2,
        "top_p": 0.8,
    }
    _write_json(run_dir / "AAAI_2014.json", payload)

    db_path = tmp_path / "results.sqlite"
    database = SQLiteDatabase(db_path)
    try:
        import_runs_to_database(runs_dir, database)
    finally:
        database.close()

    connection = sqlite3.connect(db_path)
    try:
        results_count = connection.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        runs_count = connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        authors_list_count = connection.execute(
            "SELECT COUNT(*) FROM authors_list"
        ).fetchone()[0]

        assert results_count == 1
        assert runs_count == 1
        assert authors_list_count == 2

        result_row = connection.execute("SELECT * FROM results").fetchone()
        assert result_row[0] == "paper_a"
        assert result_row[1] == 1
        assert result_row[3] == 2
        assert result_row[19] == "Example title"
        assert result_row[22] == "AAAI"
        assert result_row[23] == "2014"
        assert result_row[24] == "20250715"

        run_row = connection.execute("SELECT * FROM runs").fetchone()
        assert run_row[0] == "20250715"
        assert run_row[1] == "gpt-test"
        assert run_row[4] == 0.2
        assert run_row[5] == 0.8

        author_row = connection.execute(
            "SELECT * FROM authors_list WHERE first_name = 'Alice'"
        ).fetchone()
        assert author_row[0] == "paper_a"
        assert author_row[1] == "AAAI"
        assert author_row[2] == "2014"
        assert author_row[3] == "20250715"
        assert author_row[4] == "Alice"
        assert author_row[11] == 1
        assert author_row[12] == 2
    finally:
        connection.close()


def test_import_adds_one_run_row_per_run_directory(tmp_path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "20250715"
    run_dir.mkdir(parents=True)

    payload_one = {
        "paper_a": {"title": "A"},
        "model": "model-a",
        "prompt": "prompt-a",
        "questions": "questions-a",
        "temperature": 0.0,
        "top_p": 1.0,
    }
    payload_two = {
        "paper_b": {"title": "B"},
        "model": "model-a",
        "prompt": "prompt-a",
        "questions": "questions-a",
        "temperature": 0.0,
        "top_p": 1.0,
    }

    _write_json(run_dir / "AAAI_2014.json", payload_one)
    _write_json(run_dir / "ICML_2014.json", payload_two)

    db_path = tmp_path / "results.sqlite"
    database = SQLiteDatabase(db_path)
    try:
        import_runs_to_database(runs_dir, database)
    finally:
        database.close()

    connection = sqlite3.connect(db_path)
    try:
        runs_count = connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        results_count = connection.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        assert runs_count == 1
        assert results_count == 2
    finally:
        connection.close()


def test_results_table_contains_requested_columns(tmp_path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "20250715"
    run_dir.mkdir(parents=True)
    _write_json(
        run_dir / "AAAI_2014.json",
        {
            "paper_a": {"title": "A"},
            "model": "m",
            "prompt": "p",
            "questions": "q",
            "temperature": 0.1,
            "top_p": 0.9,
        },
    )

    db_path = tmp_path / "results.sqlite"
    database = SQLiteDatabase(db_path)
    try:
        import_runs_to_database(runs_dir, database)
    finally:
        database.close()

    connection = sqlite3.connect(db_path)
    try:
        columns = [
            row[1]
            for row in connection.execute("PRAGMA table_info(results)").fetchall()
        ]
        assert columns == [
            "key",
            "research_type_result",
            "research_type_paper_text",
            "affiliation_result",
            "affiliation_paper_text",
            "pseudocode_result",
            "pseudocode_paper_text",
            "open_source_code_result",
            "open_source_code_paper_text",
            "open_datasets_result",
            "open_datasets_paper_text",
            "dataset_splits_result",
            "dataset_splits_paper_text",
            "hardware_specification_result",
            "hardware_specification_paper_text",
            "software_dependencies_result",
            "software_dependencies_paper_text",
            "experiment_setup_result",
            "experiment_setup_paper_text",
            "title",
            "authors",
            "pdf_url",
            "venue",
            "year",
            "run",
        ]
    finally:
        connection.close()


def test_authors_list_table_contains_requested_columns(tmp_path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "20250715"
    run_dir.mkdir(parents=True)
    _write_json(
        run_dir / "AAAI_2014.json",
        {
            "paper_a": {
                "title": "A",
                "authors_list": [
                    {"first_name": "Alice", "last_name": "Author", "frist_author": 1}
                ],
            },
            "model": "m",
            "prompt": "p",
            "questions": "q",
            "temperature": 0.1,
            "top_p": 0.9,
        },
    )

    db_path = tmp_path / "results.sqlite"
    database = SQLiteDatabase(db_path)
    try:
        import_runs_to_database(runs_dir, database)
    finally:
        database.close()

    connection = sqlite3.connect(db_path)
    try:
        columns = [
            row[1]
            for row in connection.execute("PRAGMA table_info(authors_list)").fetchall()
        ]
        assert columns == [
            "key",
            "venue",
            "year",
            "run",
            "first_name",
            "last_name",
            "email",
            "institution",
            "department",
            "city",
            "country",
            "first_author",
            "author_count",
        ]
    finally:
        connection.close()


def test_missing_authors_list_creates_no_authors_rows(tmp_path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "20250715"
    run_dir.mkdir(parents=True)
    _write_json(
        run_dir / "AAAI_2014.json",
        {
            "paper_a": {"title": "A"},
            "model": "m",
            "prompt": "p",
            "questions": "q",
            "temperature": 0.1,
            "top_p": 0.9,
        },
    )

    db_path = tmp_path / "results.sqlite"
    database = SQLiteDatabase(db_path)
    try:
        import_runs_to_database(runs_dir, database)
    finally:
        database.close()

    connection = sqlite3.connect(db_path)
    try:
        assert (
            connection.execute("SELECT COUNT(*) FROM authors_list").fetchone()[0] == 0
        )
    finally:
        connection.close()


def test_cli_import_runs_to_sqlite_main(tmp_path, monkeypatch) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "20250715"
    run_dir.mkdir(parents=True)
    _write_json(
        run_dir / "AAAI_2014.json",
        {
            "paper_a": {"title": "A"},
            "model": "m",
            "prompt": "p",
            "questions": "q",
            "temperature": 0.1,
            "top_p": 0.9,
        },
    )

    db_path = tmp_path / "cli.sqlite"
    monkeypatch.setattr(
        "sys.argv",
        [
            "import_runs_to_sqlite.py",
            "--runs-dir",
            str(runs_dir),
            "--db-path",
            str(db_path),
        ],
    )

    import_runs_to_sqlite.main()

    connection = sqlite3.connect(db_path)
    try:
        results_count = connection.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        runs_count = connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        assert results_count == 1
        assert runs_count == 1
    finally:
        connection.close()
