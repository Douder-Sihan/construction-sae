from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_METADATA_FIELDS = [
    "id",
    "group_id",
    "construction",
    "condition",
    "subtype",
    "sentence",
    "target_span",
    "meaning_label",
    "has_surface_marker",
    "has_constructional_meaning",
    "domain",
    "source",
    "quality",
    "char_len",
]


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Bad JSON on line {line_no} of {path}") from exc
    if not rows:
        raise ValueError(f"No records found in {path}")
    return rows


def rows_to_metadata(rows: Iterable[dict], fields: list[str] | None = None) -> pd.DataFrame:
    fields = fields or DEFAULT_METADATA_FIELDS
    normalized = []
    for idx, row in enumerate(rows):
        item = {field: row.get(field, "") for field in fields}
        item["row_index"] = idx
        normalized.append(item)
    return pd.DataFrame(normalized)
