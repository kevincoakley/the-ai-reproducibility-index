"""Database abstractions used by the ETL importer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ResultRecord:
    """Normalized row representation for the results table."""

    key: str
    research_type_result: bool | None
    research_type_paper_text: str | None
    affiliation_result: int | None
    affiliation_paper_text: str | None
    pseudocode_result: bool | None
    pseudocode_paper_text: str | None
    open_source_code_result: bool | None
    open_source_code_paper_text: str | None
    open_datasets_result: bool | None
    open_datasets_paper_text: str | None
    dataset_splits_result: bool | None
    dataset_splits_paper_text: str | None
    hardware_specification_result: bool | None
    hardware_specification_paper_text: str | None
    software_dependencies_result: bool | None
    software_dependencies_paper_text: str | None
    experiment_setup_result: bool | None
    experiment_setup_paper_text: str | None
    title: str | None
    authors: str | None
    pdf_url: str | None
    venue: str
    year: str
    run: str


@dataclass(frozen=True)
class RunRecord:
    """Normalized row representation for the runs table."""

    run: str
    model: str | None
    prompt: str | None
    questions: str | None
    temperature: float | int | None
    top_p: float | int | None


@dataclass(frozen=True)
class AuthorListRecord:
    """Normalized row representation for the authors_list table."""

    key: str
    venue: str
    year: str
    run: str
    first_name: str | None
    last_name: str | None
    email: str | None
    institution: str | None
    department: str | None
    city: str | None
    country: str | None
    first_author: bool | None
    author_count: int


class DatabaseBackend(ABC):
    """Interface that allows different database implementations."""

    @abstractmethod
    def create_tables(self) -> None:
        """Create required tables if they do not already exist."""

    @abstractmethod
    def insert_run(self, record: RunRecord) -> None:
        """Insert one run row."""

    @abstractmethod
    def insert_result(self, record: ResultRecord) -> None:
        """Insert one result row."""

    @abstractmethod
    def insert_author_list(self, record: AuthorListRecord) -> None:
        """Insert one authors_list row."""

    @abstractmethod
    def replace_table(self, table_name: str, columns: list[str]) -> None:
        """Drop and recreate a table with the provided columns."""

    @abstractmethod
    def insert_rows(self, table_name: str, rows: list[list[str]]) -> None:
        """Insert rows into a previously created table."""

    @abstractmethod
    def commit(self) -> None:
        """Commit pending writes."""

    @abstractmethod
    def close(self) -> None:
        """Close underlying resources."""
