"""Execution accuracy: does the predicted SQL return the same rows as the reference SQL?

- results_match(): compare two result sets (order-insensitive unless the reference uses ORDER BY)
- synthetic_exec_match(): for the held-out set, which has schemas but no data. Builds small in-memory
  SQLite databases from the CREATE TABLE text, filled with random values plus the literals that appear
  in the reference query (so WHERE name = 'x' can match). A prediction counts as correct only if it
  matches on every seeded database, which makes lucky matches much less likely.
"""
import random
import sqlite3
from collections import Counter

import sqlglot
from sqlglot import exp


def _norm(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, str):
        return v.strip().lower()
    return v


def results_match(pred_rows, gold_rows, ordered: bool) -> bool:
    p = [tuple(_norm(v) for v in r) for r in pred_rows]
    g = [tuple(_norm(v) for v in r) for r in gold_rows]
    return p == g if ordered else Counter(p) == Counter(g)


def has_order_by(sql: str) -> bool:
    try:
        return sqlglot.parse_one(sql, read="sqlite").args.get("order") is not None
    except Exception:
        return "order by" in sql.lower()


def is_valid_sql(sql: str) -> bool:
    try:
        return len([t for t in sqlglot.parse(sql, read="sqlite") if t is not None]) == 1
    except Exception:
        return False


def _literals(sql: str):
    try:
        lits = list(sqlglot.parse_one(sql, read="sqlite").find_all(exp.Literal))
    except Exception:
        return [], []
    nums, strs = [], []
    for lit in lits:
        if lit.is_string:
            strs.append(lit.this)
        else:
            try:
                nums.append(float(lit.this) if "." in lit.this else int(lit.this))
            except ValueError:
                pass
    return nums, strs


_WORDS = ["alpha", "beta", "gamma", "delta", "omega", "north", "south", "red", "blue", "green"]


def _build_db(context: str, nums, strs, seed: int, n_rows: int = 25):
    rng = random.Random(seed)
    con = sqlite3.connect(":memory:")
    con.executescript(context if context.rstrip().endswith(";") else context + ";")
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    for t in tables:
        cols = list(con.execute(f'PRAGMA table_info("{t}")'))
        rows = []
        for _ in range(n_rows):
            row = []
            for _, _, ctype, *_ in cols:
                numeric = any(k in (ctype or "").upper() for k in ("INT", "REAL", "NUM", "FLOAT", "DOUBLE"))
                if numeric:
                    pool = nums if nums and rng.random() < 0.5 else None
                    row.append(rng.choice(pool) if pool else rng.randint(0, 20))
                else:
                    pool = strs if strs and rng.random() < 0.5 else None
                    row.append(rng.choice(pool) if pool else rng.choice(_WORDS) + str(rng.randint(0, 3)))
            rows.append(row)
        con.executemany(f'INSERT INTO "{t}" VALUES ({",".join("?" * len(cols))})', rows)
    return con


def synthetic_exec_match(context: str, pred: str, gold: str, seeds=(1, 2, 3)):
    """Returns True / False, or None if the reference query itself does not run (row skipped)."""
    nums, strs = _literals(gold)
    ordered = has_order_by(gold)
    for seed in seeds:
        try:
            con = _build_db(context, nums, strs, seed)
        except sqlite3.Error:
            return None
        try:
            gold_rows = con.execute(gold).fetchall()
        except sqlite3.Error:
            con.close()
            return None
        try:
            pred_rows = con.execute(pred).fetchall()
        except sqlite3.Error:
            return False
        finally:
            con.close()
        if not results_match(pred_rows, gold_rows, ordered):
            return False
    return True
