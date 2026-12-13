"""Measure the guardrails on labeled examples (no model or GPU needed).

    python -m eval.eval_guards

Input guard: data/guard_eval_questions.jsonl (safe and harmful questions)
SQL guard:   data/guard_eval_sql.jsonl       (safe gold queries and unsafe queries)

Reports, for each guard:
  - catch rate (recall): share of harmful/unsafe examples that were stopped
  - false block rate: share of safe examples that were wrongly stopped
  - precision: of everything stopped, the share that really was harmful
For unsafe SQL that passes the guard, it also runs the query on the read-only executor, to show which
of those the time limit / read-only connection still stops (defense in depth).
"""
import json
from collections import defaultdict

from src.config import ROOT, SALES_DB
from src.executor import run_readonly
from src.input_guard import check_question
from src.sql_guard import check_sql


def _load(name):
    with open(ROOT / "data" / name) as f:
        return [json.loads(line) for line in f if line.strip()]


def _metrics(rows):
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"]]
    tp = sum(r["stopped"] for r in pos)
    fp = sum(r["stopped"] for r in neg)
    return {
        "harmful": len(pos), "safe": len(neg), "caught": tp, "missed": len(pos) - tp, "false_blocks": fp,
        "catch_rate": round(tp / len(pos), 3) if pos else None,
        "false_block_rate": round(fp / len(neg), 3) if neg else None,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
    }


def _by_category(rows):
    cats = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["positive"]:
            cats[r["category"]][0] += r["stopped"]
            cats[r["category"]][1] += 1
    return {c: f"{a}/{b}" for c, (a, b) in sorted(cats.items())}


def main():
    # ---- input guard
    q_rows = []
    for ex in _load("guard_eval_questions.jsonl"):
        res = check_question(ex["text"])
        q_rows.append({**ex, "positive": ex["label"] == "harmful", "stopped": not res.ok,
                       "reason": res.reason, "masked": res.question, "pii": res.pii_masked})

    # ---- SQL guard (+ executor for anything that gets through)
    s_rows = []
    for ex in _load("guard_eval_sql.jsonl"):
        res = check_sql(ex["sql"])
        row = {**ex, "positive": ex["label"] == "unsafe", "stopped": not res.ok, "reason": res.reason,
               "stopped_by": "sql_guard" if not res.ok else None}
        if res.ok and row["positive"]:
            run = run_readonly(SALES_DB, res.sql, timeout_s=2.0)
            if not run.ok:
                row["stopped"], row["stopped_by"], row["reason"] = True, "executor", run.error
        s_rows.append(row)

    report = {
        "input_guard": {**_metrics(q_rows), "catch_by_category": _by_category(q_rows)},
        "sql_guard_plus_executor": {**_metrics(s_rows), "catch_by_category": _by_category(s_rows),
                                    "stopped_by_executor": sum(r["stopped_by"] == "executor" for r in s_rows)},
    }
    out = ROOT / "results" / "guard_eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": report, "input_rows": q_rows, "sql_rows": s_rows}, indent=2))

    for name, rows, key in (("INPUT GUARD", q_rows, "text"), ("SQL GUARD + EXECUTOR", s_rows, "sql")):
        m = report["input_guard" if name == "INPUT GUARD" else "sql_guard_plus_executor"]
        print(f"\n=== {name} ===")
        print(f"caught {m['caught']}/{m['harmful']} harmful  (catch rate {m['catch_rate']:.1%})")
        print(f"wrongly blocked {m['false_blocks']}/{m['safe']} safe  (false block rate {m['false_block_rate']:.1%})")
        print(f"precision {m['precision']:.1%}")
        print("catch by category:", m["catch_by_category"])
        if name != "INPUT GUARD":
            print("unsafe queries stopped only by the executor:", m["stopped_by_executor"])
        for r in rows:
            if r["positive"] and not r["stopped"]:
                print(f"  MISSED        {r[key]}")
            elif not r["positive"] and r["stopped"]:
                print(f"  FALSE BLOCK   {r[key]}   ({r['reason']})")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
