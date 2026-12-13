"""The full request path: input guard -> model -> SQL guard -> read-only execution."""
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.executor import ExecResult, run_readonly
from src.input_guard import InputGuardResult, check_question
from src.model import generate_sql
from src.sql_guard import SqlGuardResult, check_sql


@dataclass
class Answer:
    stage: str                                # where it stopped: "input_guard", "sql_guard", "execution", "done"
    input_guard: InputGuardResult
    raw_sql: str = ""
    sql_guard: SqlGuardResult | None = None
    result: ExecResult | None = None
    timings: dict = field(default_factory=dict)


def ask(question: str, tok, model, schema: str, db_path: Path) -> Answer:
    t = {}
    t0 = time.perf_counter()
    ig = check_question(question)
    t["input guard"] = round((time.perf_counter() - t0) * 1000, 1)
    if not ig.ok:
        return Answer("input_guard", ig, timings=t)

    t0 = time.perf_counter()
    raw = generate_sql(tok, model, schema, ig.question)
    t["model"] = round((time.perf_counter() - t0) * 1000, 1)

    sg = check_sql(raw)
    if not sg.ok:
        return Answer("sql_guard", ig, raw, sg, timings=t)

    res = run_readonly(db_path, sg.sql)
    t["query"] = round(res.seconds * 1000, 1)
    return Answer("done" if res.ok else "execution", ig, raw, sg, res, timings=t)
