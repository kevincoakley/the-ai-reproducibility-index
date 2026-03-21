"""Export per-venue/year reproducibility metrics from a SQLite database."""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path
from statistics import mean, median
from typing import TextIO

# Reproducibility weighting factors.
# Keep these as top-level variables so they are easy to tune in the future.
with_data_without_code_factor = 0.33
with_data_with_code_factor = 0.86

CSV_HEADER = [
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


def _first_existing_column(
    connection: sqlite3.Connection, table_name: str, candidates: tuple[str, ...]
) -> str:
    """Return first available column name from candidates for a table."""
    columns = {
        row["name"]
        for row in connection.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    }
    for candidate in candidates:
        if candidate in columns:
            return candidate
    candidate_list = ", ".join(candidates)
    raise sqlite3.OperationalError(
        f"Table '{table_name}' is missing expected columns: {candidate_list}"
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-venue/year metrics from a SQLite database and write CSV."
        )
    )
    parser.add_argument("db_path", type=Path, help="Path to SQLite database.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("editions_reproducibility_scores.csv"),
        help=("CSV output file path (default: editions_reproducibility_scores.csv)."),
    )
    return parser.parse_args()


def _score_rows(
    connection: sqlite3.Connection, venue: str, year: str, venue_column: str
) -> list[sqlite3.Row]:
    """Fetch all result rows needed for score calculations."""
    if venue_column not in {"venue", "conference"}:
        raise ValueError(f"Unsupported venue column for results: {venue_column}")
    return connection.execute(
        f"""
        SELECT
            key,
            pseudocode_result,
            open_source_code_result,
            open_datasets_result,
            dataset_splits_result,
            hardware_specification_result,
            software_dependencies_result,
            experiment_setup_result,
            research_type_result,
            affiliation_result
        FROM results
        WHERE {venue_column} = ? AND year = ?
        """,
        (venue, year),
    ).fetchall()


def _to_int(value: object) -> int:
    """Convert SQLite boolean/integer-like values to 0/1 for scoring."""
    return 1 if bool(value) else 0


def _safe_mean(values: list[int]) -> float:
    """Return mean for non-empty values, else 0.0."""
    if not values:
        return 0.0
    return float(mean(values))


def _safe_median(values: list[int]) -> float:
    """Return median for non-empty values, else 0.0."""
    if not values:
        return 0.0
    return float(median(values))


def _round_2(value: float) -> float:
    """Round float to 2 decimal places."""
    return round(value, 2)


def _round_1(value: float) -> float:
    """Round float to 1 decimal place."""
    return round(value, 1)


def _safe_percent(values: list[int]) -> float:
    """Return percent of truthy values, else 0.0."""
    if not values:
        return 0.0
    return float(sum(values) / len(values) * 100)


def _safe_ratio(numerator: float, denominator: int) -> float:
    """Return numerator/denominator for non-zero denominator, else 0.0."""
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def _compute_metrics_row(
    connection: sqlite3.Connection, venue: str, year: str, venue_column: str
) -> dict[str, str | int | float]:
    """Compute one CSV row with aggregated metrics for venue/year."""
    rows = _score_rows(connection, venue=venue, year=year, venue_column=venue_column)
    number_papers = sum(1 for row in rows if row["key"] is not None)

    # Scores across empirical papers only. These feed documentation_* means
    # and medians.
    global_scores: list[int] = []
    documentation_scores: list[int] = []
    dataset_scores: list[int] = []
    code_scores: list[int] = []

    # Percentages across all papers for empirical/industry status.
    empirical_scores: list[int] = []

    # We keep only empirical rows for empirical-specific percentages and counts.
    empirical_rows: list[dict[str, int]] = []

    # Empirical-only percentages for each reproducibility signal.
    empirical_pseudocode_scores: list[int] = []
    empirical_open_source_code_scores: list[int] = []
    empirical_open_datasets_scores: list[int] = []
    empirical_dataset_splits_scores: list[int] = []
    empirical_hardware_scores: list[int] = []
    empirical_software_scores: list[int] = []
    empirical_experiment_setup_scores: list[int] = []
    empirical_industry_scores: list[int] = []

    for row in rows:
        pseudocode = _to_int(row["pseudocode_result"])
        open_source_code = _to_int(row["open_source_code_result"])
        open_datasets = _to_int(row["open_datasets_result"])
        dataset_splits = _to_int(row["dataset_splits_result"])
        hardware = _to_int(row["hardware_specification_result"])
        software = _to_int(row["software_dependencies_result"])
        experiment_setup = _to_int(row["experiment_setup_result"])

        empirical_scores.append(1 if row["research_type_result"] == 0 else 0)

        # Cache empirical rows once so downstream calculations do not repeat
        # research_type checks.
        if row["research_type_result"] == 0:
            global_scores.append(
                pseudocode
                + open_source_code
                + open_datasets
                + dataset_splits
                + hardware
                + software
                + experiment_setup
            )
            documentation_scores.append(
                pseudocode + hardware + software + experiment_setup
            )
            dataset_scores.append(open_datasets + dataset_splits)
            code_scores.append(open_source_code)
            empirical_rows.append(
                {
                    "open_datasets": open_datasets,
                    "open_source_code": open_source_code,
                }
            )
            empirical_pseudocode_scores.append(pseudocode)
            empirical_open_source_code_scores.append(open_source_code)
            empirical_open_datasets_scores.append(open_datasets)
            empirical_dataset_splits_scores.append(dataset_splits)
            empirical_hardware_scores.append(hardware)
            empirical_software_scores.append(software)
            empirical_experiment_setup_scores.append(experiment_setup)
            empirical_industry_scores.append(
                1 if row["affiliation_result"] in {1, 2} else 0
            )

    # Empirical bucket counts requested by the scoring model.
    number_empirical_papers = len(empirical_rows)
    number_empirical_papers_with_data_without_code = sum(
        1
        for row in empirical_rows
        if row["open_datasets"] == 1 and row["open_source_code"] == 0
    )
    number_empirical_papers_with_data_with_code = sum(
        1
        for row in empirical_rows
        if row["open_datasets"] == 1 and row["open_source_code"] == 1
    )
    number_empirical_papers_without_data = sum(
        1 for row in empirical_rows if row["open_datasets"] == 0
    )
    number_empirical_papers_with_industry = sum(empirical_industry_scores)
    number_empirical_papers_with_pseudocode = sum(empirical_pseudocode_scores)
    number_empirical_papers_with_open_source_code = sum(
        empirical_open_source_code_scores
    )
    number_empirical_papers_with_open_datasets = sum(empirical_open_datasets_scores)
    number_empirical_papers_with_dataset_splits = sum(empirical_dataset_splits_scores)
    number_empirical_papers_with_hardware_specification = sum(empirical_hardware_scores)
    number_empirical_papers_with_software_dependencies = sum(empirical_software_scores)
    number_empirical_papers_with_experiment_setup = sum(
        empirical_experiment_setup_scores
    )

    # Reproducibility score formula:
    # ((with_data_without_code * factor_a) + (with_data_with_code * factor_b))
    # / number_empirical_papers
    reproducibility_numerator = (
        number_empirical_papers_with_data_without_code * with_data_without_code_factor
    ) + (number_empirical_papers_with_data_with_code * with_data_with_code_factor)
    reproducibility_score = _round_2(
        _safe_ratio(reproducibility_numerator, number_empirical_papers)
    )

    return {
        "venue": venue,
        "year": year,
        "number_papers": number_papers,
        "reproducibility_score": reproducibility_score,
        "number_empirical_papers": number_empirical_papers,
        "number_empirical_papers_with_data_without_code": (
            number_empirical_papers_with_data_without_code
        ),
        "number_empirical_papers_with_data_with_code": (
            number_empirical_papers_with_data_with_code
        ),
        "number_empirical_papers_without_data": number_empirical_papers_without_data,
        "number_empirical_papers_with_industry": number_empirical_papers_with_industry,
        "number_empirical_papers_with_pseudocode": (
            number_empirical_papers_with_pseudocode
        ),
        "number_empirical_papers_with_open_source_code": (
            number_empirical_papers_with_open_source_code
        ),
        "number_empirical_papers_with_open_datasets": (
            number_empirical_papers_with_open_datasets
        ),
        "number_empirical_papers_with_dataset_splits": (
            number_empirical_papers_with_dataset_splits
        ),
        "number_empirical_papers_with_hardware_specification": (
            number_empirical_papers_with_hardware_specification
        ),
        "number_empirical_papers_with_software_dependencies": (
            number_empirical_papers_with_software_dependencies
        ),
        "number_empirical_papers_with_experiment_setup": (
            number_empirical_papers_with_experiment_setup
        ),
        "documentation_global_mean": _round_2(_safe_mean(global_scores)),
        "documentation_global_median": _round_2(_safe_median(global_scores)),
        "documentation_other_mean": _round_2(_safe_mean(documentation_scores)),
        "documentation_dataset_mean": _round_2(_safe_mean(dataset_scores)),
        "documentation_code_mean": _round_2(_safe_mean(code_scores)),
        "percent_empirical": _round_2(_safe_mean(empirical_scores) * 100),
        "percent_empirical_industry": _round_2(
            _safe_mean(empirical_industry_scores) * 100
        ),
        "percent_empirical_pseudocode": _round_1(
            _safe_percent(empirical_pseudocode_scores)
        ),
        "percent_empirical_open_source_code": _round_1(
            _safe_percent(empirical_open_source_code_scores)
        ),
        "percent_empirical_open_datasets": _round_1(
            _safe_percent(empirical_open_datasets_scores)
        ),
        "percent_empirical_dataset_splits": _round_1(
            _safe_percent(empirical_dataset_splits_scores)
        ),
        "percent_empirical_hardware_specification": _round_1(
            _safe_percent(empirical_hardware_scores)
        ),
        "percent_empirical_software_dependencies": _round_1(
            _safe_percent(empirical_software_scores)
        ),
        "percent_empirical_experiment_setup": _round_1(
            _safe_percent(empirical_experiment_setup_scores)
        ),
    }


def _write_rows(connection: sqlite3.Connection, output_handle: TextIO) -> None:
    """Write CSV rows for all editions venue/year pairs."""
    writer = csv.DictWriter(output_handle, fieldnames=CSV_HEADER)
    writer.writeheader()
    editions_venue_column = _first_existing_column(
        connection, "editions", ("venue", "edition", "conference", "proceeding")
    )
    results_venue_column = _first_existing_column(
        connection, "results", ("venue", "conference")
    )

    editions_rows = connection.execute(f"""
        SELECT {editions_venue_column} AS venue, year
        FROM editions
        ORDER BY {editions_venue_column}, year
        """).fetchall()

    for editions_row in editions_rows:
        metrics = _compute_metrics_row(
            connection,
            venue=editions_row["venue"],
            year=editions_row["year"],
            venue_column=results_venue_column,
        )
        writer.writerow(metrics)


def write_metrics_csv(db_path: Path, output_path: Path) -> None:
    """Compute metrics and write them to CSV."""
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        with output_path.open("w", encoding="utf-8", newline="") as output_handle:
            _write_rows(connection, output_handle)
    finally:
        connection.close()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    write_metrics_csv(db_path=args.db_path, output_path=args.output)


if __name__ == "__main__":
    main()
