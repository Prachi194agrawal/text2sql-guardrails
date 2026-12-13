"""SQL guardrail: decide whether model-written SQL is safe to run, and rewrite it with a LIMIT.

Checks, in order:
  1. parses as SQLite, exactly one statement
  2. statement is a SELECT (or UNION / WITH ... SELECT), with no write/admin statement anywhere inside
  3. no blocked functions (file access, extension loading, ...)
  4. only allowlisted tables, no attached/other schemas, no sqlite_master
  5. only allowlisted columns; email/phone never; no SELECT * on a table that has hidden columns
  6. LIMIT forced to at most MAX_ROWS
"""
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from src.config import ALLOWED_COLUMNS, BLOCKED_COLUMNS, BLOCKED_FUNCTIONS, MAX_ROWS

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
    for star in tree.find_all(exp.Star):
        if isinstance(star.parent, exp.Count):
            continue
        hidden = used_tables & _TABLES_WITH_HIDDEN_COLUMNS
        if hidden:
            return _block(f"SELECT * on {', '.join(sorted(hidden))} would expose personal data; "
                          "name the columns instead", passed, sql)
    passed.append("columns on allowlist (no personal data)")

    # 6. force LIMIT
    limit = tree.args.get("limit")
    value = limit.args.get("expression") if limit is not None else None
    keep = (isinstance(value, exp.Literal) and value.is_int and 0 <= int(value.this) <= max_rows)
    if not keep:
        tree = tree.limit(max_rows)
    passed.append(f"LIMIT {max_rows} enforced")

    return SqlGuardResult(ok=True, sql=tree.sql(dialect="sqlite"), passed=passed)
