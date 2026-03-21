"""Import static CSV files into database tables."""

from __future__ import annotations

import csv
from pathlib import Path

from .database import DatabaseBackend

TABLE_RENAMES = {
    "conferences": "venues",
    "proceedings": "editions",
    "proceedings_metrics": "editions_reproduciblity_scores",
}

COLUMN_RENAMES = {
    "conference": "venue",
    "proceeding": "edition",
}


def _normalize_table_name(table_name: str) -> str:
    """Map legacy table names to current schema names."""
    return TABLE_RENAMES.get(table_name, table_name)


def _normalize_columns(table_name: str, columns: list[str]) -> list[str]:
    """Map legacy column names to current schema names."""
    normalized = [COLUMN_RENAMES.get(column, column) for column in columns]
    if table_name == "editions":
        normalized = [
            "venue" if column == "edition" else column for column in normalized
        ]
    if len(set(normalized)) != len(normalized):
        raise ValueError(
            "CSV header contains duplicate column names after applying renames."
        )
    return normalized


def import_csv_directory_to_database(
    csv_dir: str | Path, database: DatabaseBackend
) -> None:
    """Import all CSV files in a directory as drop-and-recreate tables."""
    csv_path = Path(csv_dir)
    for csv_file in sorted(csv_path.glob("*.csv")):
        table_name = _normalize_table_name(csv_file.stem)
        with csv_file.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                raise ValueError(f"CSV file '{csv_file}' has no header row.")
            normalized_header = _normalize_columns(table_name, header)

            rows = [row for row in reader]
            database.replace_table(table_name=table_name, columns=normalized_header)
            database.insert_rows(table_name=table_name, rows=rows)

    database.commit()
