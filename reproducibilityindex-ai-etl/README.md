# reproducibilityindex-ai-etl

Generate/update a SQLite database from JSON files in `runs/` and static CSV files in `csv/`.

## Generate SQLite DB

1. Install dependencies:
```bash
uv sync
```

2. Import JSON run data (`results` and `runs` tables):
```bash
uv run python import_runs_to_sqlite.py --runs-dir runs --db-path results.sqlite
```

3. Import static CSV tables (drops/recreates each table from CSV filename/header):
```bash
uv run python import_csv_to_sqlite.py --csv-dir csv --db-path results.sqlite
```

4. Export Year and Venue stats to CSV:
```bash
uv run export_paper_stats.py --output csv/ results.sqlite
```

5. Export Edition stats to CSV:
```bash
uv run export_edition_reproducibility_score.py --output csv/editions_reproducibility_scores.csv results.sqlite
```

6. Normalize institution names:
```bash
uv run normalize_institutions.py --mapping-csv grouped_institutions/grouped_institutions.csv
```

7. Export Country and Institution Documentation and Reproducibility scores to CSV:
```bash
uv run export_reproducibility_score.py --output csv/countries_documentation_scores.csv results.sqlite --min-contributing-papers 25 --format csv --authors-list-column country --score documentation
uv run export_reproducibility_score.py --output csv/countries_reproducibility_scores.csv results.sqlite --min-contributing-papers 25 --format csv --authors-list-column country --score reproducibility
uv run export_reproducibility_score.py --output csv/institutions_documentation_scores.csv results.sqlite --min-contributing-papers 100 --format csv --authors-list-column institution_normalized --score documentation
uv run export_reproducibility_score.py --output csv/institutions_reproducibility_scores.csv results.sqlite --min-contributing-papers 100 --format csv --authors-list-column institution_normalized --score reproducibility
```

8. Reimport static CSV tables (drops/recreates each table from CSV filename/header)
```bash
uv run import_csv_to_sqlite.py
```