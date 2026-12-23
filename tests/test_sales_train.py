"""Tests for the generated sales-database training pairs (data/make_sales_train.py).   Run: pytest -q"""
import json
import random

import pytest

from src.config import ALLOWED_COLUMNS, ROOT, SALES_DB
from src.executor import run_readonly
from src.input_guard import check_question
from src.sql_guard import check_sql


@pytest.fixture(scope="module")
def pairs():
    if not SALES_DB.exists():
        from data.make_sales_db import build
        build()
    from data.make_sales_train import augment, generate, validate
    eval_rows = [json.loads(line) for line in open(ROOT / "data" / "sales_eval.jsonl")]
    kept, _ = validate(augment(generate(0), random.Random(0)), eval_rows)
    return kept


def test_enough_pairs_at_every_level(pairs):
    assert len(pairs) >= 2000
    levels = {r["level"] for r in pairs}
    assert levels == {"easy", "medium", "hard"}


def test_every_pair_passes_both_guards_and_runs(pairs):
    for r in pairs:
        assert check_question(r["question"]).ok, r["question"]
        guard = check_sql(r["sql"])
        assert guard.ok, (r["sql"], guard.reason)
        assert run_readonly(SALES_DB, guard.sql).ok, r["sql"]


def test_no_personal_data_in_training_sql(pairs):
    # Check real column names, not text: 'Noise Cancelling Headphones' contains "phone".
    import sqlglot
    from sqlglot import exp

    from src.config import BLOCKED_COLUMNS
    for r in pairs:
        cols = {c.name.lower() for c in sqlglot.parse_one(r["sql"], read="sqlite").find_all(exp.Column)}
        assert not cols & BLOCKED_COLUMNS, r["sql"]


def test_test_questions_are_not_in_training(pairs):
    from data.make_sales_train import _canon_q, _canon_sql
    eval_rows = [json.loads(line) for line in open(ROOT / "data" / "sales_eval.jsonl")]
    test_q = {_canon_q(r["question"]) for r in eval_rows}
    test_sql = {_canon_sql(r["sql"]) for r in eval_rows}
    for r in pairs:
        assert _canon_q(r["question"]) not in test_q, r["question"]
        assert _canon_sql(r["sql"]) not in test_sql, r["sql"]


def test_every_table_is_covered(pairs):
    used = " ".join(r["sql"].lower() for r in pairs)
    for table in ALLOWED_COLUMNS:
        assert f"from {table}" in used or f"join {table}" in used, table


def test_generation_is_deterministic():
    from data.make_sales_train import augment, generate
    a = augment(generate(0), random.Random(0))
    b = augment(generate(0), random.Random(0))
    assert a == b


def test_load_sales_train_matches_public_columns(tmp_path):
    from src.data import load_sales_train
    from src.schema import schema_text
    f = tmp_path / "pairs.jsonl"
    f.write_text(json.dumps({"family": "x", "level": "easy", "question": "How many orders are there?",
                             "sql": "SELECT COUNT(*) FROM orders"}) + "\n")
    ds = load_sales_train(f, repeat=3)
    assert len(ds) == 3
    assert set(ds.column_names) == {"question", "context", "answer"}
    assert ds[0]["context"] == schema_text(SALES_DB)      # same schema text the app gives the model
    assert ds[0]["answer"] == "SELECT COUNT(*) FROM orders"
