"""Turn a SQLite database into the CREATE TABLE text the model sees.

Only allowlisted columns are shown, so the model is never told that email or phone exist.
"""
import sqlite3
from pathlib import Path

from src.config import ALLOWED_COLUMNS


def schema_text(db_path: Path, allowed: dict[str, set[str]] | None = ALLOWED_COLUMNS) -> str:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
        parts = []
        for t in tables:
            if allowed is not None and t not in allowed:
                continue
            cols = []
            for _, name, ctype, _, _, pk in con.execute(f'PRAGMA table_info("{t}")'):
                if allowed is not None and name not in allowed[t]:
                    continue
                cols.append(f"{name} {ctype}" + (" PRIMARY KEY" if pk else ""))
            fks = [f"FOREIGN KEY ({frm}) REFERENCES {ref}({to})"
                   for _, _, ref, frm, to, *_ in con.execute(f'PRAGMA foreign_key_list("{t}")')]
            parts.append(f"CREATE TABLE {t} (" + ", ".join(cols + fks) + ");")
        return "\n".join(parts)
    finally:
        con.close()
