import yaml

#!/usr/bin/env python3
"""
For each .csv file in the current directory:
- Read the "Filename" column as a list
- Remove a trailing ".pdf" (case-insensitive) from each entry
- Write the resulting list to a .yaml file with the same base name
"""

import csv
import pathlib
import re
import sys

PDF_SUFFIX_RE = re.compile(r"\.pdf$", re.IGNORECASE)


def strip_pdf_suffix(value: str) -> str:
    """Remove a trailing .pdf (case-insensitive) from a string."""
    return PDF_SUFFIX_RE.sub("", value.strip())


def yaml_list(items: list[str]) -> str:
    """
    Emit a simple YAML list:
    - item1
    - item2
    """
    # Basic YAML escaping for strings with special chars.
    out_lines: list[str] = []
    for s in items:
        if s == "" or any(ch in s for ch in [":", "#", "{", "}", "[", "]", ",", "&", "*", "!", "|", ">", "'", '"', "%", "@", "`"]) or s.strip() != s or "  " in s:
            # Use double quotes and escape backslashes/quotes/newlines.
            escaped = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            out_lines.append(f'- "{escaped}"')
        else:
            out_lines.append(f"- {s}")
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def process_csv(csv_path: pathlib.Path) -> None:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "Filename" not in reader.fieldnames:
            raise KeyError(f'Missing required column "Filename" in {csv_path.name}')

        filenames: list[str] = []
        for row in reader:
            raw = row.get("Filename")
            if raw is None:
                continue
            raw = str(raw).strip()
            if raw == "":
                continue
            filenames.append(strip_pdf_suffix(raw))

    yaml_path = csv_path.with_suffix(".yaml")
    yaml_path.write_text(yaml_list(filenames), encoding="utf-8")
    print(f"Wrote {yaml_path.name} ({len(filenames)} items)")


def main() -> int:
    cwd = pathlib.Path(".")
    csv_files = sorted(p for p in cwd.iterdir() if p.is_file() and p.suffix.lower() == ".csv")

    if not csv_files:
        print("No .csv files found in the current directory.", file=sys.stderr)
        return 1

    rc = 0
    for csv_path in csv_files:
        try:
            process_csv(csv_path)
        except Exception as e:
            rc = 2
            print(f"Error processing {csv_path.name}: {e}", file=sys.stderr)

    return rc


if __name__ == "__main__":
    raise SystemExit(main())