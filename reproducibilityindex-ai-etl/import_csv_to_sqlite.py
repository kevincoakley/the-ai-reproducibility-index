"""CLI entrypoint to import static CSV files into a SQLite database."""

from __future__ import annotations

import argparse
from pathlib import Path

from etl.csv_importer import import_csv_directory_to_database
from etl.sqlite_db import SQLiteDatabase


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Import CSV files from csv/ into a SQLite database."
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=Path("csv"),
        help="Directory containing CSV files (default: csv).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("results.sqlite"),
        help="SQLite database file path (default: results.sqlite).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the CSV import process."""
    args = parse_args()
    database = SQLiteDatabase(args.db_path)
    try:
        import_csv_directory_to_database(args.csv_dir, database)
    finally:
        database.close()


if __name__ == "__main__":
    main()
