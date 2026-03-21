"""Normalize institution names in the authors_list table."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

SMALL_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "de",
    "del",
    "di",
    "du",
    "for",
    "in",
    "of",
    "on",
    "the",
    "to",
    "van",
    "von",
}

PUNCTUATION_PATTERN = re.compile(r"[,:;(){}\[\]/]+")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
SOURCE_COLUMN = "institution"
TARGET_COLUMN = "institution_normalized"


@dataclass(frozen=True)
class ReplacementRule:
    """Map one raw institution value to its canonical replacement."""

    source: str
    target: str
    row_count: int
    group_key: str


@dataclass(frozen=True)
class NormalizationStats:
    """Summary of planned or applied normalization updates."""

    distinct_values: int
    variant_groups: int
    replacements: int
    rows_to_update: int


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Normalize authors_list.institution variants in a SQLite database."
        )
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("results.sqlite"),
        help="Path to SQLite database (default: results.sqlite).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned updates without writing changes.",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=25,
        help="Number of replacement rules to print (default: 25).",
    )
    parser.add_argument(
        "--mapping-csv",
        type=Path,
        default=None,
        help=(
            "Optional CSV mapping file where the first column is canonical and "
            "remaining columns are variants."
        ),
    )
    return parser.parse_args()


def normalize_institutions(
    db_path: Path, *, dry_run: bool = False, mapping_csv: Path | None = None
) -> tuple[NormalizationStats, list[ReplacementRule]]:
    """Normalize institution values and optionally apply the updates."""
    with sqlite3.connect(db_path) as connection:
        connection.execute("BEGIN")
        _validate_schema(connection)
        _ensure_normalized_column(connection)
        _copy_source_to_target(connection)

        initial_counts = _load_institution_counts(connection, column_name=TARGET_COLUMN)
        normalization_rules = _build_replacement_rules(initial_counts)
        counts_after_normalization = _counts_after_rules(
            initial_counts, normalization_rules
        )

        mapping_rules: list[ReplacementRule] = []
        if mapping_csv is not None:
            mapping_lookup = _load_mapping_csv(mapping_csv)
            mapping_rules = _build_mapping_rules(
                counts_after_normalization, mapping_lookup
            )

        rules = normalization_rules + mapping_rules

        rows_to_update = sum(rule.row_count for rule in rules)
        stats = NormalizationStats(
            distinct_values=len(initial_counts),
            variant_groups=len({rule.group_key for rule in normalization_rules}),
            replacements=len(rules),
            rows_to_update=rows_to_update,
        )

        if normalization_rules:
            connection.executemany(
                f"UPDATE authors_list SET {TARGET_COLUMN} = ? "
                f"WHERE {TARGET_COLUMN} = ?",
                [(rule.target, rule.source) for rule in normalization_rules],
            )
        if mapping_rules:
            connection.executemany(
                f"UPDATE authors_list SET {TARGET_COLUMN} = ? "
                f"WHERE {TARGET_COLUMN} = ?",
                [(rule.target, rule.source) for rule in mapping_rules],
            )

        if dry_run:
            connection.rollback()
        else:
            connection.commit()

        return stats, rules


def _ensure_normalized_column(connection: sqlite3.Connection) -> None:
    """Add authors_list.institution_normalized if the column does not exist."""
    columns = {
        row[1] for row in connection.execute('PRAGMA table_info("authors_list")')
    }
    if TARGET_COLUMN in columns:
        return
    connection.execute(f"ALTER TABLE authors_list ADD COLUMN {TARGET_COLUMN} TEXT")


def _copy_source_to_target(connection: sqlite3.Connection) -> None:
    """Copy authors_list.institution into authors_list.institution_normalized."""
    connection.execute(f"UPDATE authors_list SET {TARGET_COLUMN} = {SOURCE_COLUMN}")


def _load_institution_counts(
    connection: sqlite3.Connection, *, column_name: str
) -> Counter[str]:
    """Load non-empty institution values with row counts for one column."""
    if column_name not in {SOURCE_COLUMN, TARGET_COLUMN}:
        raise ValueError(f"Unsupported column for institution counts: {column_name}")

    rows = connection.execute(f"""
        SELECT {column_name}, COUNT(*) AS row_count
        FROM authors_list
        WHERE {column_name} IS NOT NULL AND trim({column_name}) <> ''
        GROUP BY {column_name}
        """).fetchall()
    return Counter({row[0]: int(row[1]) for row in rows})


def _validate_schema(connection: sqlite3.Connection) -> None:
    """Ensure authors_list.institution exists before attempting updates."""
    table_exists = connection.execute("""
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = 'authors_list'
        """).fetchone()
    if table_exists is None:
        raise sqlite3.OperationalError("Table 'authors_list' does not exist.")

    columns = {
        row[1] for row in connection.execute('PRAGMA table_info("authors_list")')
    }
    if SOURCE_COLUMN not in columns:
        raise sqlite3.OperationalError(
            "Table 'authors_list' is missing column 'institution'."
        )


def _counts_after_rules(
    counts_by_value: Counter[str], rules: list[ReplacementRule]
) -> Counter[str]:
    """Project table counts after applying source->target replacement rules."""
    updated = Counter(counts_by_value)
    for rule in rules:
        row_count = updated.get(rule.source, 0)
        if row_count <= 0:
            continue
        updated[rule.source] -= row_count
        if updated[rule.source] <= 0:
            updated.pop(rule.source, None)
        updated[rule.target] += row_count
    return updated


def _load_mapping_csv(mapping_csv: Path) -> dict[str, str]:
    """Load canonical/variation mappings from a CSV file."""
    lookup: dict[str, str] = {}
    with mapping_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row_index, row in enumerate(reader, start=1):
            if not row:
                continue

            canonical = _compact_whitespace(row[0])
            if not canonical:
                continue

            values = [canonical]
            values.extend(_compact_whitespace(cell) for cell in row[1:])
            for value in values:
                if not value:
                    continue
                key = value.casefold()
                existing = lookup.get(key)
                if existing is not None and existing != canonical:
                    raise ValueError(
                        "Conflicting mapping in CSV at "
                        f"line {row_index}: '{value}' maps to both "
                        f"'{existing}' and '{canonical}'."
                    )
                lookup[key] = canonical
    return lookup


def _build_mapping_rules(
    counts_by_value: Counter[str], mapping_lookup: dict[str, str]
) -> list[ReplacementRule]:
    """Build replacement rules from explicit CSV mappings."""
    rules: list[ReplacementRule] = []
    for source, row_count in counts_by_value.items():
        canonical = mapping_lookup.get(_compact_whitespace(source).casefold())
        if canonical is None:
            continue
        if source == canonical:
            continue
        rules.append(
            ReplacementRule(
                source=source,
                target=canonical,
                row_count=row_count,
                group_key=f"csv:{canonical.casefold()}",
            )
        )

    rules.sort(key=lambda rule: (-rule.row_count, rule.target, rule.source))
    return rules


def _build_replacement_rules(counts_by_value: Counter[str]) -> list[ReplacementRule]:
    """Build source->target replacement rules for variant groups."""
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for value, row_count in counts_by_value.items():
        grouped[_group_key(_compact_whitespace(value))][value] += row_count

    rules: list[ReplacementRule] = []
    for group_key, variants in grouped.items():
        if len(variants) <= 1:
            continue

        canonical = _compact_whitespace(_select_canonical_value(variants))
        for source, row_count in variants.items():
            if source == canonical:
                continue
            rules.append(
                ReplacementRule(
                    source=source,
                    target=canonical,
                    row_count=row_count,
                    group_key=group_key,
                )
            )

    rules.sort(key=lambda rule: (-rule.row_count, rule.target, rule.source))
    return rules


def _group_key(value: str) -> str:
    """Build a normalization key for grouping institution variants."""
    normalized = unicodedata.normalize("NFKD", value)
    normalized = "".join(
        char for char in normalized if not unicodedata.combining(char)
    ).casefold()
    normalized = normalized.replace("&", " and ")

    tokens = TOKEN_PATTERN.findall(normalized)
    if tokens and tokens[0] == "the":
        tokens = tokens[1:]
    if "university" in tokens:
        tokens = [token for token in tokens if token != "at"]
    return " ".join(tokens)


def _select_canonical_value(variants: Counter[str]) -> str:
    """Choose a canonical institution value for one variant group."""
    has_university_without_at = any(
        "university" in TOKEN_PATTERN.findall(value.casefold())
        and "at" not in TOKEN_PATTERN.findall(value.casefold())
        for value in variants
    )

    ranked = sorted(
        variants.items(),
        key=lambda item: (
            _leading_the_penalty(item[0]),
            _punctuation_penalty(item[0]),
            _connector_penalty(item[0], prefer_no_at=has_university_without_at),
            _stopword_casing_penalty(item[0]),
            -_brand_case_bonus(item[0]),
            -item[1],
            len(_compact_whitespace(item[0])),
            _compact_whitespace(item[0]).casefold(),
        ),
    )
    return ranked[0][0]


def _leading_the_penalty(value: str) -> int:
    """Prefer names without a leading article."""
    return int(_compact_whitespace(value).casefold().startswith("the "))


def _punctuation_penalty(value: str) -> int:
    """Prefer names without separators like commas and parenthesis."""
    return int(PUNCTUATION_PATTERN.search(value) is not None)


def _connector_penalty(value: str, *, prefer_no_at: bool) -> int:
    """Penalize university names containing 'at' when an at-less variant exists."""
    if not prefer_no_at:
        return 0

    tokens = TOKEN_PATTERN.findall(value.casefold())
    return int("university" in tokens and "at" in tokens)


def _stopword_casing_penalty(value: str) -> int:
    """Prefer lowercase connector words (for, of, and, etc.)."""
    penalty = 0
    for index, token in enumerate(_compact_whitespace(value).split()):
        if index == 0:
            continue
        if token.casefold() in SMALL_WORDS and token != token.lower():
            penalty += 1
    return penalty


def _brand_case_bonus(value: str) -> int:
    """Prefer mixed-case brand tokens such as DeepMind."""
    bonus = 0
    for token in re.findall(r"[A-Za-z0-9]+", value):
        if (
            len(token) > 1
            and re.search(r"[a-z]", token)
            and re.search(r"[A-Z]", token[1:])
        ):
            bonus += 1
    return bonus


def _compact_whitespace(value: str) -> str:
    """Collapse repeated whitespace and trim edges."""
    return " ".join(value.strip().split())


def _print_summary(
    stats: NormalizationStats,
    rules: list[ReplacementRule],
    *,
    dry_run: bool,
    preview: int,
) -> None:
    """Print normalization summary and a preview of replacement rules."""
    mode = "Dry run" if dry_run else "Applied"
    print(f"{mode} normalization")
    print(f"- Distinct institution values: {stats.distinct_values}")
    print(f"- Variant groups to normalize: {stats.variant_groups}")
    print(f"- Replacement rules: {stats.replacements}")
    print(f"- Rows affected: {stats.rows_to_update}")

    if not rules:
        return

    print(f"\nPreview (first {max(preview, 0)} replacements):")
    for rule in rules[: max(preview, 0)]:
        print(f"- {rule.row_count:>5} row(s): '{rule.source}' -> '{rule.target}'")


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    stats, rules = normalize_institutions(
        args.db_path, dry_run=args.dry_run, mapping_csv=args.mapping_csv
    )
    _print_summary(stats, rules, dry_run=args.dry_run, preview=args.preview)


if __name__ == "__main__":
    main()
