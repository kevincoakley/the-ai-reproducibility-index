"""Import JSON run outputs into a database backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .database import AuthorListRecord, DatabaseBackend, ResultRecord, RunRecord

METADATA_KEYS = {"model", "prompt", "questions", "temperature", "top_p"}


def _to_bool(value: Any) -> bool | None:
    """Normalize integer/bool values to bool."""
    if value is None:
        return None
    return bool(value)


def _venue_and_year(file_name: str) -> tuple[str, str]:
    """Parse venue and year from a filename like AAAI_2014.json."""
    stem = Path(file_name).stem
    venue, year = stem.split("_", maxsplit=1)
    return venue, year


def _build_run_record(run_name: str, payload: dict[str, Any]) -> RunRecord:
    """Build one run record from top-level metadata in a file payload."""
    return RunRecord(
        run=run_name,
        model=payload.get("model"),
        prompt=payload.get("prompt"),
        questions=payload.get("questions"),
        temperature=payload.get("temperature"),
        top_p=payload.get("top_p"),
    )


def _build_result_records(
    run_name: str, venue: str, year: str, payload: dict[str, Any]
) -> list[ResultRecord]:
    """Extract normalized results rows from one JSON payload."""
    records: list[ResultRecord] = []
    for key, value in payload.items():
        if key in METADATA_KEYS or not isinstance(value, dict):
            continue

        records.append(
            ResultRecord(
                key=key,
                research_type_result=_to_bool(
                    value.get("research_type", {}).get("result")
                ),
                research_type_paper_text=value.get("research_type", {}).get(
                    "paper_text"
                ),
                affiliation_result=value.get("affiliation", {}).get("result"),
                affiliation_paper_text=value.get("affiliation", {}).get("paper_text"),
                pseudocode_result=_to_bool(value.get("pseudocode", {}).get("result")),
                pseudocode_paper_text=value.get("pseudocode", {}).get("paper_text"),
                open_source_code_result=_to_bool(
                    value.get("open_source_code", {}).get("result")
                ),
                open_source_code_paper_text=value.get("open_source_code", {}).get(
                    "paper_text"
                ),
                open_datasets_result=_to_bool(
                    value.get("open_datasets", {}).get("result")
                ),
                open_datasets_paper_text=value.get("open_datasets", {}).get(
                    "paper_text"
                ),
                dataset_splits_result=_to_bool(
                    value.get("dataset_splits", {}).get("result")
                ),
                dataset_splits_paper_text=value.get("dataset_splits", {}).get(
                    "paper_text"
                ),
                hardware_specification_result=_to_bool(
                    value.get("hardware_specification", {}).get("result")
                ),
                hardware_specification_paper_text=value.get(
                    "hardware_specification", {}
                ).get("paper_text"),
                software_dependencies_result=_to_bool(
                    value.get("software_dependencies", {}).get("result")
                ),
                software_dependencies_paper_text=value.get(
                    "software_dependencies", {}
                ).get("paper_text"),
                experiment_setup_result=_to_bool(
                    value.get("experiment_setup", {}).get("result")
                ),
                experiment_setup_paper_text=value.get("experiment_setup", {}).get(
                    "paper_text"
                ),
                title=value.get("title"),
                authors=value.get("authors"),
                pdf_url=value.get("pdf_url"),
                venue=venue,
                year=year,
                run=run_name,
            )
        )

    return records


def _build_authors_list_records(
    run_name: str, venue: str, year: str, payload: dict[str, Any]
) -> list[AuthorListRecord]:
    """Extract normalized authors_list rows from one JSON payload."""
    records: list[AuthorListRecord] = []
    for key, value in payload.items():
        if key in METADATA_KEYS or not isinstance(value, dict):
            continue

        authors_list = value.get("authors_list")
        if not isinstance(authors_list, list):
            continue

        author_count = len(authors_list)
        for author in authors_list:
            if not isinstance(author, dict):
                continue
            records.append(
                AuthorListRecord(
                    key=key,
                    venue=venue,
                    year=year,
                    run=run_name,
                    first_name=author.get("first_name"),
                    last_name=author.get("last_name"),
                    email=author.get("email"),
                    institution=author.get("institution"),
                    department=author.get("department"),
                    city=author.get("city"),
                    country=author.get("country"),
                    first_author=_to_bool(
                        author.get("frist_author", author.get("first_author"))
                    ),
                    author_count=author_count,
                )
            )

    return records


def import_runs_to_database(runs_dir: str | Path, database: DatabaseBackend) -> None:
    """Import all JSON files in runs_dir/*/*.json into the backend."""
    runs_path = Path(runs_dir)
    database.create_tables()

    for run_dir in sorted(path for path in runs_path.iterdir() if path.is_dir()):
        for json_file in sorted(run_dir.glob("*.json")):
            venue, year = _venue_and_year(json_file.name)
            payload = json.loads(json_file.read_text(encoding="utf-8"))

            database.insert_run(_build_run_record(run_dir.name, payload))
            for record in _build_result_records(run_dir.name, venue, year, payload):
                database.insert_result(record)
            for record in _build_authors_list_records(
                run_dir.name, venue, year, payload
            ):
                database.insert_author_list(record)

    database.commit()
