from __future__ import annotations

import csv
import sqlite3

from normalize_institutions import normalize_institutions


def _create_authors_table(db_path, institutions: list[str | None]) -> None:
    connection = sqlite3.connect(db_path)
    try:
        connection.execute("CREATE TABLE authors_list (institution TEXT)")
        connection.executemany(
            "INSERT INTO authors_list (institution) VALUES (?)",
            [(institution,) for institution in institutions],
        )
        connection.commit()
    finally:
        connection.close()


def _write_mapping_csv(path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


def test_normalize_institutions_merges_ucsd_variants(tmp_path) -> None:
    db_path = tmp_path / "results.sqlite"
    _create_authors_table(
        db_path,
        [
            "University Of California San Diego",
            "University Of California, San Diego",
            "University of California San Diego",
            "University of California at San Diego",
            "University of California, San Diego",
            "Stanford University",
            None,
            "   ",
        ],
    )

    stats, _ = normalize_institutions(db_path, dry_run=False)

    assert stats.variant_groups == 1
    assert stats.rows_to_update == 4

    connection = sqlite3.connect(db_path)
    try:
        normalized_rows = connection.execute("""
            SELECT institution_normalized, COUNT(*)
            FROM authors_list
            WHERE institution_normalized LIKE 'University%California%San Diego%'
            GROUP BY institution_normalized
            """).fetchall()
        assert normalized_rows == [("University of California San Diego", 5)]

        source_distinct = connection.execute("""
            SELECT COUNT(DISTINCT institution)
            FROM authors_list
            WHERE institution LIKE 'University%California%San Diego%'
            """).fetchone()[0]
        assert source_distinct == 5
    finally:
        connection.close()


def test_normalize_institutions_dry_run_does_not_modify_rows(tmp_path) -> None:
    db_path = tmp_path / "results.sqlite"
    _create_authors_table(
        db_path,
        [
            "University Of California, Berkeley",
            "University of California Berkeley",
        ],
    )

    stats, _ = normalize_institutions(db_path, dry_run=True)
    assert stats.variant_groups == 1
    assert stats.rows_to_update == 1

    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute("""
            SELECT institution
            FROM authors_list
            ORDER BY institution
            """).fetchall()
        assert rows == [
            ("University Of California, Berkeley",),
            ("University of California Berkeley",),
        ]
    finally:
        connection.close()


def test_normalize_institutions_requires_authors_list_table(tmp_path) -> None:
    db_path = tmp_path / "results.sqlite"
    connection = sqlite3.connect(db_path)
    try:
        connection.execute("CREATE TABLE results (key TEXT)")
        connection.commit()
    finally:
        connection.close()

    try:
        normalize_institutions(db_path, dry_run=False)
    except sqlite3.OperationalError as exc:
        assert "authors_list" in str(exc)
    else:
        raise AssertionError("Expected sqlite3.OperationalError for missing table.")


def test_normalize_institutions_applies_mapping_csv_after_normalization(
    tmp_path,
) -> None:
    db_path = tmp_path / "results.sqlite"
    mapping_csv = tmp_path / "mapping.csv"
    _create_authors_table(
        db_path,
        [
            "University Of California San Diego",
            "University Of California, San Diego",
            "University of California San Diego",
            "University of California at San Diego",
            "University of California, San Diego",
            "Stanford University",
        ],
    )
    _write_mapping_csv(
        mapping_csv,
        [
            [
                "UC San Diego",
                "University of California San Diego",
                "University of California, San Diego",
            ],
            ["Stanford University"],
        ],
    )

    stats, rules = normalize_institutions(
        db_path, dry_run=False, mapping_csv=mapping_csv
    )
    assert stats.replacements == len(rules)
    assert any(rule.target == "UC San Diego" for rule in rules)

    connection = sqlite3.connect(db_path)
    try:
        normalized_rows = connection.execute("""
            SELECT institution_normalized, COUNT(*)
            FROM authors_list
            GROUP BY institution_normalized
            ORDER BY institution_normalized
            """).fetchall()
        assert normalized_rows == [("Stanford University", 1), ("UC San Diego", 5)]

        source_rows = connection.execute("""
            SELECT institution, COUNT(*)
            FROM authors_list
            GROUP BY institution
            ORDER BY institution
            """).fetchall()
        assert source_rows == [
            ("Stanford University", 1),
            ("University Of California San Diego", 1),
            ("University Of California, San Diego", 1),
            ("University of California San Diego", 1),
            ("University of California at San Diego", 1),
            ("University of California, San Diego", 1),
        ]
    finally:
        connection.close()


def test_normalize_institutions_mapping_csv_dry_run_does_not_modify_rows(
    tmp_path,
) -> None:
    db_path = tmp_path / "results.sqlite"
    mapping_csv = tmp_path / "mapping.csv"
    _create_authors_table(
        db_path,
        [
            "OpenAI",
            "Open AI",
            "Other Institution",
        ],
    )
    _write_mapping_csv(
        mapping_csv,
        [["OpenAI", "Open AI", "", "   "], ["Unrelated Canonical", "Unused Variant"]],
    )

    stats, _ = normalize_institutions(db_path, dry_run=True, mapping_csv=mapping_csv)
    assert stats.replacements >= 1

    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute("""
            SELECT institution, COUNT(*)
            FROM authors_list
            GROUP BY institution
            ORDER BY institution
            """).fetchall()
        assert rows == [("Open AI", 1), ("OpenAI", 1), ("Other Institution", 1)]
    finally:
        connection.close()


def test_normalize_institutions_mapping_csv_conflicting_variation_raises(
    tmp_path,
) -> None:
    db_path = tmp_path / "results.sqlite"
    mapping_csv = tmp_path / "mapping.csv"
    _create_authors_table(db_path, ["Open AI"])
    _write_mapping_csv(
        mapping_csv,
        [
            ["OpenAI", "Open AI"],
            ["Different Canonical", "Open AI"],
        ],
    )

    try:
        normalize_institutions(db_path, dry_run=False, mapping_csv=mapping_csv)
    except ValueError as exc:
        assert "Conflicting mapping" in str(exc)
    else:
        raise AssertionError("Expected ValueError for conflicting mapping CSV.")


def test_normalize_institutions_creates_normalized_column_and_copies_values(
    tmp_path,
) -> None:
    db_path = tmp_path / "results.sqlite"
    _create_authors_table(db_path, ["MIT", "Stanford University"])

    normalize_institutions(db_path, dry_run=False)

    connection = sqlite3.connect(db_path)
    try:
        columns = [
            row[1]
            for row in connection.execute(
                'PRAGMA table_info("authors_list")'
            ).fetchall()
        ]
        assert "institution_normalized" in columns

        copied_rows = connection.execute("""
            SELECT institution, institution_normalized
            FROM authors_list
            ORDER BY institution
            """).fetchall()
        assert copied_rows == [
            ("MIT", "MIT"),
            ("Stanford University", "Stanford University"),
        ]
    finally:
        connection.close()
