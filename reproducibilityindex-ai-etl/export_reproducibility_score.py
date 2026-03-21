"""Export fractional documentation scores from a SQLite database.

Notation used in this module matches the manuscript:
- D_p: documentation score for paper p
- n_{p,c}: number of authors from group c on paper p
- N_p: total author count for paper p
- w_{p,c} = n_{p,c} / N_p
- S_c = sum_p (w_{p,c} * D_p)
- W_c = sum_p w_{p,c}
- N_c: unweighted distinct paper count for group c
- D_bar_c = S_c / W_c
- SE_c = sqrt((N_c / (N_c - 1)) * sum_p (w_{p,c}^2 * (D_p - D_bar_c)^2) / (W_c^2))
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

SUPPORTED_AUTHORS_LIST_COLUMNS = {"country", "institution_normalized"}
SUPPORTED_SCORE_TYPES = {"documentation", "reproducibility"}

SCORE_COMPONENT_COLUMNS = [
    "pseudocode_result",
    "open_source_code_result",
    "open_datasets_result",
    "dataset_splits_result",
    "hardware_specification_result",
    "software_dependencies_result",
    "experiment_setup_result",
]

REPRODUCIBILITY_WITH_DATA_WITHOUT_CODE_FACTOR = 0.33
REPRODUCIBILITY_WITH_DATA_WITH_CODE_FACTOR = 0.86


def _authors_list_venue_column(connection: sqlite3.Connection) -> str:
    """Resolve the venue column name used by authors_list."""
    columns = {
        row["name"]
        for row in connection.execute('PRAGMA table_info("authors_list")').fetchall()
    }
    if "venue" in columns:
        return "venue"
    if "conference" in columns:
        return "conference"
    raise sqlite3.OperationalError(
        "Table 'authors_list' is missing expected column: venue/conference"
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute fractional documentation scores grouped by country/institution."
        )
    )
    parser.add_argument(
        "db_path",
        nargs="?",
        type=Path,
        default=Path("results.sqlite"),
        help="Path to SQLite database (default: results.sqlite).",
    )
    parser.add_argument(
        "--venue",
        "--conference",
        dest="venue",
        type=str,
        default=None,
        help="Optional venue filter using authors_list.venue/conference.",
    )
    parser.add_argument(
        "--year",
        type=str,
        default=None,
        help="Optional year filter using authors_list.year.",
    )
    parser.add_argument(
        "--authors-list-column",
        choices=sorted(SUPPORTED_AUTHORS_LIST_COLUMNS),
        default="country",
        help=(
            "authors_list column used for grouping "
            "(supported: country, institution; default: country)."
        ),
    )
    parser.add_argument(
        "--score",
        choices=sorted(SUPPORTED_SCORE_TYPES),
        default="documentation",
        help=(
            "Score type to compute "
            "(supported: documentation, reproducibility; default: documentation)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path. If omitted, prints to terminal.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "csv"),
        default="json",
        help="Output format for terminal/file output (default: json).",
    )
    parser.add_argument(
        "--min-contributing-papers",
        type=int,
        default=None,
        help=(
            "Optional minimum distinct contributing papers (N_c). "
            "Groups below this threshold are excluded."
        ),
    )
    return parser.parse_args()


def compute_documentation_score(paper_results: pd.DataFrame) -> pd.Series:
    """Compute the documentation score for each paper row."""
    # Convert component columns to numeric; treat null/invalid as 0.
    numeric_components = (
        paper_results.loc[:, SCORE_COMPONENT_COLUMNS]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
    )
    # Match SQL CASE WHEN semantics:
    # non-zero -> 1, zero -> 0, then sum across all score components.
    binary_components = numeric_components.ne(0).astype(int)
    return binary_components.sum(axis=1)


def compute_reproducibility_score(paper_results: pd.DataFrame) -> pd.Series:
    """Compute the reproducibility score for each paper row."""
    components = (
        paper_results.loc[:, ["open_source_code_result", "open_datasets_result"]]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
    )
    has_code = components["open_source_code_result"].ne(0)
    has_data = components["open_datasets_result"].ne(0)

    return pd.Series(
        np.where(
            has_data & has_code,
            REPRODUCIBILITY_WITH_DATA_WITH_CODE_FACTOR,
            np.where(
                has_data,
                REPRODUCIBILITY_WITH_DATA_WITHOUT_CODE_FACTOR,
                0.0,
            ),
        ),
        index=paper_results.index,
        dtype=float,
    )


def _bootstrap_weighted_mean_ci(
    scores: np.ndarray,
    weights: np.ndarray,
    fallback_value: float,
) -> tuple[float, float]:
    """Compute a bootstrap CI for the weighted mean with a safe fallback."""

    def weighted_mean(sample_scores: np.ndarray, sample_weights: np.ndarray) -> float:
        return float(np.average(sample_scores, weights=sample_weights))

    for method in ("BCa", "percentile"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                interval = stats.bootstrap(
                    (scores, weights),
                    weighted_mean,
                    confidence_level=0.95,
                    n_resamples=10000,
                    method=method,
                    paired=True,
                    random_state=0,
                    vectorized=False,
                ).confidence_interval
            except ValueError:
                continue

        ci95_lower = float(interval.low)
        ci95_upper = float(interval.high)
        if np.isfinite(ci95_lower) and np.isfinite(ci95_upper):
            return ci95_lower, ci95_upper

    return fallback_value, fallback_value


def calculate_weighted_mean_se_ci(
    scores: list[float] | np.ndarray,
    weights: list[float] | np.ndarray,
) -> tuple[float, float, float, float]:
    """Calculate weighted mean, robust standard error, and a bootstrap CI."""
    score_array = np.asarray(scores, dtype=float)
    weight_array = np.asarray(weights, dtype=float)

    if score_array.shape != weight_array.shape:
        raise ValueError("scores and weights must have the same shape.")
    if score_array.size == 0:
        raise ValueError("scores and weights must be non-empty.")

    total_weight = float(weight_array.sum())
    if total_weight <= 0:
        raise ValueError("weights must sum to a positive value.")

    mean = float(np.average(score_array, weights=weight_array))

    if score_array.size > 1:
        standard_error = float(
            np.sqrt(
                (score_array.size / (score_array.size - 1))
                * np.sum(weight_array**2 * (score_array - mean) ** 2)
                / (total_weight**2)
            )
        )
    else:
        standard_error = 0.0

    if score_array.size > 1 and not np.allclose(score_array, score_array[0]):
        ci95_lower, ci95_upper = _bootstrap_weighted_mean_ci(
            score_array, weight_array, fallback_value=mean
        )
    else:
        ci95_lower = mean
        ci95_upper = mean

    return mean, standard_error, ci95_lower, ci95_upper


def _metric_columns(score: str) -> list[str]:
    """Return metric output column names for the chosen score type."""
    return [
        f"total_fractional_{score}_score",
        "fractional_paper_count",
        f"mean_fractional_{score}_score",
        "standard_error",
        "ci95_lower",
        "ci95_upper",
        "contributing_papers",
    ]


def _score_components(score: str) -> list[str]:
    """Return scoring component columns for summary metadata."""
    if score == "documentation":
        return SCORE_COMPONENT_COLUMNS
    return ["open_source_code_result", "open_datasets_result"]


def _score_max(score: str) -> float:
    """Return the maximum paper score for the selected score type."""
    if score == "documentation":
        return float(len(SCORE_COMPONENT_COLUMNS))
    return REPRODUCIBILITY_WITH_DATA_WITH_CODE_FACTOR


def _build_paper_scores(
    author_results: pd.DataFrame,
    score_column: str,
    score_function: Any,
) -> pd.DataFrame:
    """Build one score row per paper."""
    paper_scores = author_results[["key", *SCORE_COMPONENT_COLUMNS]].drop_duplicates(
        subset=["key"], keep="first"
    )
    paper_scores = paper_scores.copy()
    paper_scores[score_column] = score_function(paper_scores)
    return paper_scores[["key", score_column]]


def _prepare_author_rows(
    author_results: pd.DataFrame,
    paper_scores: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize author-level rows and attach the per-paper score."""
    author_rows = author_results[
        ["key", "venue", "year", "group_value", "author_count"]
    ].copy()
    author_rows["author_count"] = pd.to_numeric(
        author_rows["author_count"], errors="coerce"
    )
    author_rows = author_rows.loc[author_rows["author_count"] > 0].copy()
    if author_rows.empty:
        return author_rows

    author_rows = author_rows.merge(paper_scores, on="key", how="inner")
    author_rows["paper_fractional_weight"] = 1.0 / author_rows["author_count"]
    author_rows["group_value"] = (
        author_rows["group_value"].fillna("").astype(str).str.strip()
    )
    return author_rows


def _missing_group_fraction(author_rows: pd.DataFrame) -> float:
    """Return the fraction of author slots with an unknown grouping value."""
    total_author_slot_weight = float(author_rows["paper_fractional_weight"].sum())
    missing_group_weight = float(
        author_rows.loc[
            author_rows["group_value"] == "", "paper_fractional_weight"
        ].sum()
    )
    if total_author_slot_weight <= 0:
        return 0.0
    return missing_group_weight / total_author_slot_weight


def _build_paper_group(
    known_group_rows: pd.DataFrame,
    score_column: str,
) -> pd.DataFrame:
    """Aggregate author rows into one weighted row per group-paper pair."""
    paper_group = (
        known_group_rows.groupby(["group_value", "key"], as_index=False)
        .agg(
            paper_fractional_weight=("paper_fractional_weight", "sum"),
            **{score_column: (score_column, "first")},
        )
        .copy()
    )
    paper_group["fractional_score"] = (
        paper_group["paper_fractional_weight"] * paper_group[score_column]
    )
    return paper_group


def _build_uncertainty_frame(
    paper_group: pd.DataFrame,
    score_column: str,
    mean_score_column: str,
) -> pd.DataFrame:
    """Calculate group-level mean, standard error, and confidence interval."""
    uncertainty_rows: list[dict[str, float | str]] = []
    for group_value, group_rows in paper_group.groupby("group_value", sort=False):
        mean, standard_error, ci95_lower, ci95_upper = calculate_weighted_mean_se_ci(
            scores=group_rows[score_column].to_numpy(dtype=float),
            weights=group_rows["paper_fractional_weight"].to_numpy(dtype=float),
        )
        uncertainty_rows.append(
            {
                "group_value": str(group_value),
                mean_score_column: mean,
                "standard_error": standard_error,
                "ci95_lower": ci95_lower,
                "ci95_upper": ci95_upper,
            }
        )

    return pd.DataFrame(uncertainty_rows)


def _round_metric_values(metrics: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Round floating-point metric columns for output."""
    rounded = metrics.copy()
    for column in columns:
        rounded[column] = rounded[column].round(2)
    return rounded


def _fetch_author_results(
    db_path: Path,
    authors_list_column: str,
    venue: str | None = None,
    year: str | None = None,
) -> pd.DataFrame:
    """Fetch author-level rows joined to results with optional filters."""
    if authors_list_column not in SUPPORTED_AUTHORS_LIST_COLUMNS:
        raise ValueError("--authors-list-column must be one of: country, institution.")

    query = f"""
        SELECT
            a.key,
            a.{{venue_column}} AS venue,
            a.year,
            a.{authors_list_column} AS group_value,
            a.author_count,
            r.pseudocode_result,
            r.open_source_code_result,
            r.open_datasets_result,
            r.dataset_splits_result,
            r.hardware_specification_result,
            r.software_dependencies_result,
            r.experiment_setup_result
        FROM authors_list AS a
        INNER JOIN results AS r ON a.key = r.key
        WHERE r.research_type_result = 0
    """

    params: list[str] = []
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        venue_column = _authors_list_venue_column(connection)
        formatted_query = query.format(venue_column=venue_column)
        if venue is not None:
            formatted_query += f" AND a.{venue_column} = ?"
            params.append(venue)
        if year is not None:
            formatted_query += " AND a.year = ?"
            params.append(year)
        formatted_query += f" ORDER BY a.{venue_column}, a.year, a.key"
        return pd.read_sql_query(formatted_query, connection, params=params)


def _empty_metrics(authors_list_column: str, metric_columns: list[str]) -> pd.DataFrame:
    """Return an empty metrics DataFrame with expected columns."""
    return pd.DataFrame(columns=[authors_list_column, *metric_columns])


def _calculate_group_metrics(
    author_results: pd.DataFrame,
    authors_list_column: str,
    score: str,
) -> tuple[pd.DataFrame, float, int, int]:
    """Calculate grouped fractional documentation metrics and uncertainty."""
    metric_columns = _metric_columns(score)
    score_column = f"{score}_score"
    total_score_column = f"total_fractional_{score}_score"
    mean_score_column = f"mean_fractional_{score}_score"

    score_function = (
        compute_documentation_score
        if score == "documentation"
        else compute_reproducibility_score
    )

    if author_results.empty:
        return _empty_metrics(authors_list_column, metric_columns), 0.0, 0, 0

    paper_scores = _build_paper_scores(
        author_results,
        score_column=score_column,
        score_function=score_function,
    )
    author_rows = _prepare_author_rows(author_results, paper_scores)

    if author_rows.empty:
        return _empty_metrics(authors_list_column, metric_columns), 0.0, 0, 0

    # Missing-group handling:
    # keep unknown author slots in the denominator of total authorship share,
    # but do not assign those slots to any group numerator.
    missing_fraction = _missing_group_fraction(author_rows)

    known_group_rows = author_rows.loc[author_rows["group_value"] != ""].copy()
    if known_group_rows.empty:
        return (
            _empty_metrics(authors_list_column, metric_columns),
            missing_fraction,
            int(author_rows["key"].nunique()),
            int(author_rows.shape[0]),
        )

    # Step 1:
    # w_{p,c} = n_{p,c} / N_p
    # Grouping by (group_value, key) sums author-level 1/N_p shares to n_{p,c}/N_p.
    paper_group = _build_paper_group(known_group_rows, score_column)

    # Step 2 and Step 3:
    # S_c = sum_p(w_{p,c} * D_p)
    # W_c = sum_p(w_{p,c})
    # D_bar_c = S_c / W_c
    metrics = (
        paper_group.groupby("group_value", as_index=False)
        .agg(
            **{total_score_column: ("fractional_score", "sum")},
            fractional_paper_count=("paper_fractional_weight", "sum"),
            contributing_papers=("key", "nunique"),
        )
        .copy()
    )
    metrics = metrics.merge(
        _build_uncertainty_frame(
            paper_group,
            score_column=score_column,
            mean_score_column=mean_score_column,
        ),
        on="group_value",
        how="left",
    )

    metrics = metrics.sort_values(
        by=[
            mean_score_column,
            "fractional_paper_count",
            "group_value",
        ],
        ascending=[False, False, True],
    )
    metrics = _round_metric_values(
        metrics,
        columns=[
            total_score_column,
            "fractional_paper_count",
            mean_score_column,
            "standard_error",
            "ci95_lower",
            "ci95_upper",
        ],
    )

    metrics = metrics.rename(columns={"group_value": authors_list_column})
    return (
        metrics[[authors_list_column, *metric_columns]],
        missing_fraction,
        int(author_rows["key"].nunique()),
        int(author_rows.shape[0]),
    )


def generate_report(
    db_path: Path,
    authors_list_column: str = "country",
    score: str = "documentation",
    venue: str | None = None,
    year: str | None = None,
    min_contributing_papers: int | None = None,
) -> dict[str, Any]:
    """Build a structured report for grouped fractional documentation scores."""
    if authors_list_column not in SUPPORTED_AUTHORS_LIST_COLUMNS:
        raise ValueError("--authors-list-column must be one of: country, institution.")
    if score not in SUPPORTED_SCORE_TYPES:
        raise ValueError("--score must be one of: documentation, reproducibility.")

    author_results = _fetch_author_results(
        db_path,
        authors_list_column=authors_list_column,
        venue=venue,
        year=year,
    )
    metrics, missing_fraction, papers_analyzed, author_rows_analyzed = (
        _calculate_group_metrics(
            author_results, authors_list_column=authors_list_column, score=score
        )
    )

    if min_contributing_papers is not None:
        if min_contributing_papers < 0:
            raise ValueError("--min-contributing-papers must be >= 0.")
        metrics = metrics.loc[
            metrics["contributing_papers"] >= min_contributing_papers
        ].copy()

    return {
        "summary": {
            "database": str(db_path),
            "filters": {
                "venue": venue,
                "year": year,
                "score": score,
                "authors_list_column": authors_list_column,
                "min_contributing_papers": min_contributing_papers,
            },
            "papers_analyzed": papers_analyzed,
            "author_rows_analyzed": author_rows_analyzed,
            "groups_reported": int(metrics.shape[0]),
            "missing_group_author_slot_fraction": round(missing_fraction, 6),
            "score_components": _score_components(score),
            "score_max": _score_max(score),
        },
        "groups": metrics.to_dict(orient="records"),
    }


def _render_json(report: dict[str, Any]) -> str:
    """Serialize report to formatted JSON."""
    return json.dumps(report, indent=2)


def _render_csv(report: dict[str, Any]) -> str:
    """Serialize group rows to CSV."""
    rows = pd.DataFrame(report["groups"])
    group_column = report["summary"]["filters"]["authors_list_column"]
    score = report["summary"]["filters"]["score"]
    rows = rows.reindex(columns=[group_column, *_metric_columns(score)])
    return rows.to_csv(index=False)


def _write_output(payload: str, output_path: Path | None = None) -> None:
    """Write payload to file when requested, otherwise print to terminal."""
    if output_path is None:
        print(payload)
        return
    output_path.write_text(payload, encoding="utf-8")


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    report = generate_report(
        db_path=args.db_path,
        authors_list_column=args.authors_list_column,
        score=args.score,
        venue=args.venue,
        year=args.year,
        min_contributing_papers=args.min_contributing_papers,
    )
    payload = _render_json(report) if args.format == "json" else _render_csv(report)
    _write_output(payload, output_path=args.output)


if __name__ == "__main__":
    main()
