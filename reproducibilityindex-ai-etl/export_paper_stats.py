"""Export paper totals grouped by year and venue from a SQLite database."""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Export year and venue paper totals from the results table into CSV files."
        )
    )
    parser.add_argument("db_path", type=Path, help="Path to SQLite database.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("csv"),
        help="Output directory for CSV files (default: csv).",
    )
    return parser.parse_args()


def _fetch_year_stats(connection: sqlite3.Connection) -> list[tuple[str, int]]:
    """Fetch total number of result rows grouped by year."""
    rows = connection.execute("""
        SELECT year, COUNT(*) AS total
        FROM results
        WHERE year IS NOT NULL AND TRIM(year) != ''
        GROUP BY year
        ORDER BY CAST(year AS INTEGER), year
        """).fetchall()
    return [(str(row[0]), int(row[1])) for row in rows]


def _fetch_venue_stats(connection: sqlite3.Connection) -> list[tuple[str, int]]:
    """Fetch total number of result rows grouped by venue."""
    rows = connection.execute("""
        SELECT venue, COUNT(*) AS total
        FROM results
        WHERE venue IS NOT NULL AND TRIM(venue) != ''
        GROUP BY venue
        ORDER BY venue
        """).fetchall()
    return [(str(row[0]), int(row[1])) for row in rows]


def _write_csv(
    output_path: Path, header: list[str], rows: list[tuple[str, int]]
) -> None:
    """Write a CSV file with header and rows."""
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def write_paper_stats(db_path: Path, output_dir: Path) -> None:
    """Write year_stats.csv and venue_stats.csv into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(db_path)
    try:
        year_rows = _fetch_year_stats(connection)
        venue_rows = _fetch_venue_stats(connection)
    finally:
        connection.close()

    _write_csv(output_dir / "year_stats.csv", ["year", "total"], year_rows)
    _write_csv(output_dir / "venue_stats.csv", ["venue", "total"], venue_rows)


def main() -> None:
    """Run export process from CLI arguments."""
    args = parse_args()
    write_paper_stats(db_path=args.db_path, output_dir=args.output)


if __name__ == "__main__":
    main()
