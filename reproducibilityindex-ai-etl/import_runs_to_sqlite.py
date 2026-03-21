"""CLI entrypoint to import run JSON files into a SQLite database."""

from __future__ import annotations

import argparse
from pathlib import Path

from etl import SQLiteDatabase, import_runs_to_database


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Import JSON files from runs/ into a SQLite database."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Directory containing run subdirectories (default: runs).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("results.sqlite"),
        help="SQLite database file path (default: results.sqlite).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the import process."""
    args = parse_args()
    database = SQLiteDatabase(args.db_path)
    try:
        import_runs_to_database(args.runs_dir, database)
    finally:
        database.close()


if __name__ == "__main__":
    main()
