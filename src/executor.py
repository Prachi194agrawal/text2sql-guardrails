"""Run SQL on SQLite safely: read-only connection, query_only mode, and a time limit."""
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.config import MAX_VALUE_BYTES, QUERY_TIMEOUT_S


@dataclass
class ExecResult:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    error: str = ""
    seconds: float = 0.0


def run_readonly(db_path: Path, sql: str, timeout_s: float = QUERY_TIMEOUT_S) -> ExecResult:
    # mode=ro: the file is opened read-only, so even a query that slipped past the guard cannot write.
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")
    if hasattr(con, "setlimit"):          # Python 3.11+: no single value over 1 MB
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
    start = time.perf_counter()
    # Called every 10k SQLite VM steps; returning non-zero aborts the query ("interrupted").
    con.set_progress_handler(lambda: int(time.perf_counter() - start > timeout_s), 10_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description or []]
        return ExecResult(True, cols, rows, seconds=time.perf_counter() - start)
    except sqlite3.Error as e:
        msg = str(e)
        if "interrupted" in msg:
            msg = f"query stopped after {timeout_s:.0f}s time limit"
        return ExecResult(False, error=msg, seconds=time.perf_counter() - start)
    finally:
        con.close()
