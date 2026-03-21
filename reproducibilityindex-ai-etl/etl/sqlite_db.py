"""SQLite implementation of the database backend."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import re

from .database import AuthorListRecord, DatabaseBackend, ResultRecord, RunRecord

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SQLiteDatabase(DatabaseBackend):
    """SQLite database backend used by the ETL importer."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row

    def create_tables(self) -> None:
        """Create the runs, results, and authors_list tables."""
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS results (
                key TEXT,
                research_type_result BOOLEAN,
                research_type_paper_text TEXT,
                affiliation_result INTEGER,
                affiliation_paper_text TEXT,
                pseudocode_result BOOLEAN,
                pseudocode_paper_text TEXT,
                open_source_code_result BOOLEAN,
                open_source_code_paper_text TEXT,
                open_datasets_result BOOLEAN,
                open_datasets_paper_text TEXT,
                dataset_splits_result BOOLEAN,
                dataset_splits_paper_text TEXT,
                hardware_specification_result BOOLEAN,
                hardware_specification_paper_text TEXT,
                software_dependencies_result BOOLEAN,
                software_dependencies_paper_text TEXT,
                experiment_setup_result BOOLEAN,
                experiment_setup_paper_text TEXT,
                title TEXT,
                authors TEXT,
                pdf_url TEXT,
                venue TEXT,
                year TEXT,
                run TEXT
            )
            """)
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                run TEXT PRIMARY KEY,
                model TEXT,
                prompt TEXT,
                questions TEXT,
                temperature REAL,
                top_p REAL
            )
            """)
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS authors_list (
                key TEXT,
                venue TEXT,
                year TEXT,
                run TEXT,
                first_name TEXT,
                last_name TEXT,
                email TEXT,
                institution TEXT,
                department TEXT,
                city TEXT,
                country TEXT,
                first_author BOOLEAN,
                author_count INTEGER
            )
            """)
        self._migrate_legacy_schema()
        self.connection.commit()

    def insert_run(self, record: RunRecord) -> None:
        """Insert one run row and ignore duplicates by run directory."""
        self.connection.execute(
            """
            INSERT OR IGNORE INTO runs (run, model, prompt, questions, temperature, top_p)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record.run,
                record.model,
                record.prompt,
                record.questions,
                record.temperature,
                record.top_p,
            ),
        )

    def insert_result(self, record: ResultRecord) -> None:
        """Insert one results row."""
        self.connection.execute(
            """
            INSERT INTO results (
                key,
                research_type_result,
                research_type_paper_text,
                affiliation_result,
                affiliation_paper_text,
                pseudocode_result,
                pseudocode_paper_text,
                open_source_code_result,
                open_source_code_paper_text,
                open_datasets_result,
                open_datasets_paper_text,
                dataset_splits_result,
                dataset_splits_paper_text,
                hardware_specification_result,
                hardware_specification_paper_text,
                software_dependencies_result,
                software_dependencies_paper_text,
                experiment_setup_result,
                experiment_setup_paper_text,
                title,
                authors,
                pdf_url,
                venue,
                year,
                run
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.key,
                record.research_type_result,
                record.research_type_paper_text,
                record.affiliation_result,
                record.affiliation_paper_text,
                record.pseudocode_result,
                record.pseudocode_paper_text,
                record.open_source_code_result,
                record.open_source_code_paper_text,
                record.open_datasets_result,
                record.open_datasets_paper_text,
                record.dataset_splits_result,
                record.dataset_splits_paper_text,
                record.hardware_specification_result,
                record.hardware_specification_paper_text,
                record.software_dependencies_result,
                record.software_dependencies_paper_text,
                record.experiment_setup_result,
                record.experiment_setup_paper_text,
                record.title,
                record.authors,
                record.pdf_url,
                record.venue,
                record.year,
                record.run,
            ),
        )

    def insert_author_list(self, record: AuthorListRecord) -> None:
        """Insert one authors_list row."""
        self.connection.execute(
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
                department,
                city,
                country,
                first_author,
                author_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.key,
                record.venue,
                record.year,
                record.run,
                record.first_name,
                record.last_name,
                record.email,
                record.institution,
                record.department,
                record.city,
                record.country,
                record.first_author,
                record.author_count,
            ),
        )

    def replace_table(self, table_name: str, columns: list[str]) -> None:
        """Drop and recreate a generic table with TEXT columns."""
        _validate_identifier(table_name)
        if not columns:
            raise ValueError(f"Table '{table_name}' has no columns.")
        for column in columns:
            _validate_identifier(column)

        columns_sql = ", ".join(f'"{column}" TEXT' for column in columns)
        self.connection.execute(f'DROP TABLE IF EXISTS "{table_name}"')
        self.connection.execute(f'CREATE TABLE "{table_name}" ({columns_sql})')

    def insert_rows(self, table_name: str, rows: list[list[str]]) -> None:
        """Insert rows for a generic table."""
        _validate_identifier(table_name)
        if not rows:
            return
        placeholders = ", ".join("?" for _ in rows[0])
        self.connection.executemany(
            f'INSERT INTO "{table_name}" VALUES ({placeholders})', rows
        )

    def commit(self) -> None:
        """Commit pending writes."""
        self.connection.commit()

    def close(self) -> None:
        """Close the SQLite connection."""
        self.connection.close()

    def _migrate_legacy_schema(self) -> None:
        """Rename legacy table/column names to the current schema."""
        self._rename_table_if_present("conferences", "venues")
        self._rename_table_if_present("proceedings", "editions")
        self._rename_table_if_present(
            "proceedings_metrics", "editions_reproduciblity_scores"
        )

        table_rows = self.connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        for row in table_rows:
            table_name = row["name"]
            if table_name.startswith("sqlite_"):
                continue
            self._rename_column_if_present(table_name, "conference", "venue")
            self._rename_column_if_present(table_name, "proceeding", "edition")
        self._rename_column_if_present("editions", "edition", "venue")

    def _rename_table_if_present(self, old_name: str, new_name: str) -> None:
        """Rename one table only when source exists and destination does not."""
        _validate_identifier(old_name)
        _validate_identifier(new_name)
        if not self._table_exists(old_name) or self._table_exists(new_name):
            return
        self.connection.execute(f'ALTER TABLE "{old_name}" RENAME TO "{new_name}"')

    def _rename_column_if_present(
        self, table_name: str, old_column: str, new_column: str
    ) -> None:
        """Rename one column only when source exists and destination does not."""
        _validate_identifier(table_name)
        _validate_identifier(old_column)
        _validate_identifier(new_column)
        if not self._table_exists(table_name):
            return
        if not self._column_exists(table_name, old_column):
            return
        if self._column_exists(table_name, new_column):
            return
        self.connection.execute(
            f'ALTER TABLE "{table_name}" RENAME COLUMN "{old_column}" TO "{new_column}"'
        )

    def _table_exists(self, table_name: str) -> bool:
        """Return whether a table exists in the database."""
        _validate_identifier(table_name)
        row = self.connection.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table' AND name = ?
            """,
            (table_name,),
        ).fetchone()
        return row is not None

    def _column_exists(self, table_name: str, column_name: str) -> bool:
        """Return whether a table contains a given column."""
        _validate_identifier(table_name)
        _validate_identifier(column_name)
        columns = self.connection.execute(
            f'PRAGMA table_info("{table_name}")'
        ).fetchall()
        return any(row["name"] == column_name for row in columns)


def _validate_identifier(value: str) -> None:
    """Allow only safe SQL identifiers used as table/column names."""
    if not IDENTIFIER_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid SQL identifier: {value}")
