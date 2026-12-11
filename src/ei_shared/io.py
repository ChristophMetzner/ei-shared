"""Reading and writing result tables (Parquet) with embedded provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROVENANCE_KEY = b"provenance"


def write_parquet(df: pd.DataFrame, path: str | Path, provenance: dict[str, Any]) -> Path:
    """Write ``df`` to ``path`` and store ``provenance`` as JSON in the file metadata."""
    path = Path(path)
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[PROVENANCE_KEY] = json.dumps(provenance, default=str).encode()
    table = table.replace_schema_metadata(meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def read_provenance(path: str | Path) -> dict[str, Any]:
    """Return the provenance record of a Parquet file written by :func:`write_parquet`."""
    meta = pq.read_schema(path).metadata or {}
    if PROVENANCE_KEY not in meta:
        raise KeyError(f"{path} has no provenance record")
    return json.loads(meta[PROVENANCE_KEY])
