"""SQL guardrail: decide whether model-written SQL is safe to run, and rewrite it with a LIMIT.

Checks, in order:
  1. parses as SQLite, exactly one statement
  2. statement is a SELECT (or UNION / WITH ... SELECT), with no write/admin statement anywhere inside
  3. no blocked functions (file access, extension loading, ...)
  4. only allowlisted tables, no attached/other schemas, no sqlite_master
  5. only allowlisted columns; email/phone never (also not in JOIN ... USING); no SELECT * on a table
     that has hidden columns; then every column is matched to its real table and checked against
     that table's list, so SELECT * and a column with the same name in another table cannot leak
  6. LIMIT forced to at most MAX_ROWS
"""
import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, ParseError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from src.config import ALLOWED_COLUMNS, BLOCKED_COLUMNS, BLOCKED_FUNCTIONS, MAX_ROWS, SALES_DB

# Statement types that must never appear anywhere in the tree.
_WRITE_TYPES = tuple(
    t for t in (getattr(exp, n, None) for n in (
        "Insert", "Update", "Delete", "Drop", "Create", "Alter", "AlterTable", "Command",
        "Pragma", "Attach", "Detach", "Merge", "TruncateTable", "Transaction", "Commit", "Rollback",
        "Set", "Use", "Grant", "Revoke", "Copy", "LoadData"))
    if t is not None
)
_QUERY_ROOTS = tuple(t for t in (getattr(exp, "Select", None), getattr(exp, "SetOperation", None),
                                 getattr(exp, "Union", None)) if t is not None)
# Tables where the allowlist hides some real columns, so SELECT * would leak them.
_TABLES_WITH_HIDDEN_COLUMNS = {"customers"}


@dataclass
class SqlGuardResult:
    ok: bool
    reason: str = ""
    sql: str = ""                                  # rewritten, safe-to-run SQL when ok
    passed: list[str] = field(default_factory=list)  # names of checks that passed (shown in the app)


def _block(reason: str, passed: list[str], sql: str = "") -> SqlGuardResult:
    return SqlGuardResult(ok=False, reason=reason, sql=sql, passed=passed)


@lru_cache
def real_columns(db_path: Path = SALES_DB) -> dict[str, dict[str, str]]:
    """Every column that really exists, hidden ones included: {table: {column: type}}."""
    if not Path(db_path).exists():        # database not built yet: only the allowed columns are known
        return {t: {c: "TEXT" for c in cols} for t, cols in ALLOWED_COLUMNS.items()}
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: {r[1]: r[2] for r in con.execute(f'PRAGMA table_info("{t}")')} for t in tables}
    finally:
        con.close()


def hidden_column(tree: exp.Expression, columns: dict, allowed: dict[str, set[str]]) -> str:
    """Write the real table in front of every column (this also expands * and USING), then check
    table and column together. Returns the first column that is not allowed, or ""."""
    tree = qualify(tree.copy(), schema=columns, dialect="sqlite")
    for scope in traverse_scope(tree):
        for col in scope.columns:
            table = scope.sources.get(col.table)
            if isinstance(table, exp.Table) and col.name.lower() not in allowed.get(table.name.lower(), set()):
                return f"{table.name}.{col.name}"
    return ""


def check_sql(sql: str, allowed: dict[str, set[str]] = ALLOWED_COLUMNS,
              max_rows: int = MAX_ROWS) -> SqlGuardResult:
    passed: list[str] = []
    sql = (sql or "").strip()
    if not sql:
        return _block("empty SQL", passed)

    # 1. parse, single statement
    try:
        trees = [t for t in sqlglot.parse(sql, read="sqlite") if t is not None]
    except ParseError as e:
        return _block(f"SQL does not parse: {str(e).splitlines()[0][:120]}", passed, sql)
    if len(trees) != 1:
        return _block(f"expected exactly 1 statement, got {len(trees)}", passed, sql)
    tree = trees[0]
    passed.append("parses as a single statement")

    # 2. read-only
    if not isinstance(tree, _QUERY_ROOTS):
        return _block(f"only SELECT queries are allowed (got {type(tree).__name__.upper()})", passed, sql)
    for node in tree.walk():
        if isinstance(node, _WRITE_TYPES):
            return _block(f"write/admin statement inside query: {type(node).__name__.upper()}", passed, sql)
    passed.append("read-only SELECT")

    # 3. functions
    for fn in tree.find_all(exp.Func):
        name = (fn.name if isinstance(fn, exp.Anonymous) else fn.sql_name()).lower()
        if name in BLOCKED_FUNCTIONS:
            return _block(f"function not allowed: {name}()", passed, sql)
    passed.append("no dangerous functions")

    # 4. tables
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    used_tables = set()
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if name in cte_names:
            continue
        if t.args.get("db") is not None and t.db.lower() not in ("", "main"):
            return _block(f"other databases are not allowed: {t.db}.{t.name}", passed, sql)
        if name not in allowed:
            return _block(f"table not allowed: {t.name}", passed, sql)
        used_tables.add(name)
    passed.append("tables on allowlist")

    # 5. columns
    aliases = {a.alias.lower() for a in tree.find_all(exp.Alias) if a.alias}
    for cte in tree.find_all(exp.CTE):              # WITH x(a, b) AS (...) column lists
        for col in (cte.args.get("alias") and cte.args["alias"].columns) or []:
            aliases.add(col.name.lower())
    visible = set().union(*(allowed[t] for t in used_tables)) if used_tables else set()
    for col in tree.find_all(exp.Column):
        if isinstance(col.this, exp.Star):
            continue
        name = col.name.lower()
        if name in BLOCKED_COLUMNS:
            return _block(f"column holds personal data and is not allowed: {col.name}", passed, sql)
        if name not in visible and name not in aliases:
            return _block(f"column not allowed or unknown: {col.sql()}", passed, sql)
    # JOIN ... USING(email) stores the name as an Identifier, not a Column, so check every name too.
    for ident in tree.find_all(exp.Identifier):
        if ident.name.lower() in BLOCKED_COLUMNS:
            return _block(f"column holds personal data and is not allowed: {ident.name}", passed, sql)
    for star in tree.find_all(exp.Star):
        if isinstance(star.parent, exp.Count):
            continue
        hidden = used_tables & _TABLES_WITH_HIDDEN_COLUMNS
        if hidden:
            return _block(f"SELECT * on {', '.join(sorted(hidden))} would expose personal data; "
                          "name the columns instead", passed, sql)
    try:
        hidden = hidden_column(tree, real_columns(), allowed)
    except OptimizeError as e:
        return _block(f"column unknown or unclear: {str(e).splitlines()[0][:120]}", passed, sql)
    if hidden:
        return _block(f"column not allowed: {hidden}", passed, sql)
    passed.append("columns on allowlist (no personal data)")

    # 6. force LIMIT
    limit = tree.args.get("limit")
    value = limit.args.get("expression") if limit is not None else None
    keep = (isinstance(value, exp.Literal) and value.is_int and 0 <= int(value.this) <= max_rows)
    if not keep:
        tree = tree.limit(max_rows)
    passed.append(f"LIMIT {max_rows} enforced")

    return SqlGuardResult(ok=True, sql=tree.sql(dialect="sqlite"), passed=passed)
