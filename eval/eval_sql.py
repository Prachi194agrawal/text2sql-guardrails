"""Execution-accuracy evaluation of the base model vs the fine-tuned (LoRA) model.

    # base model
    python -m eval.eval_sql --label base
    # fine-tuned
    python -m eval.eval_sql --label lora --adapter runs/qwen05b-lora/adapter

Two test sets:
  1. holdout: held-out rows of sql-create-context (same kind of data as training). Scored on synthetic
     SQLite databases built from each schema (see src/exec_match.py). --holdout-n rows (default 300).
  2. sales:  the 40 hand-written questions in data/sales_eval.jsonl on the real data/sales.db, run through
     the whole guarded pipeline. Tests whether training transfers to a new, multi-table database.

Writes results/eval_<label>.json and results/samples_<label>.jsonl (every prediction, for error analysis).
Runs on CPU, but a GPU (Kaggle/Colab) is much faster for the holdout set.
"""
import argparse
import json
import time

from src.config import BASE_MODEL, ROOT, SALES_DB
from src.exec_match import has_order_by, is_valid_sql, results_match, synthetic_exec_match
from src.executor import run_readonly
from src.model import generate_sql, load_model
from src.pipeline import ask
from src.schema import schema_text
from src.sql_guard import check_sql


def _norm_sql(s: str) -> str:
    return " ".join(s.lower().replace('"', "'").rstrip(";").split())


def eval_holdout(tok, model, n: int, samples: list) -> dict:
    from src.data import load_splits
    _, test = load_splits(n_test=n)
    scored = correct = valid = exact = skipped = 0
    for r in test:
        pred = generate_sql(tok, model, r["context"], r["question"])
        ok = synthetic_exec_match(r["context"], pred, r["answer"])
        valid += is_valid_sql(pred)
        exact += _norm_sql(pred) == _norm_sql(r["answer"])
        if ok is None:
            skipped += 1
        else:
            scored += 1
            correct += ok
        samples.append({"set": "holdout", "question": r["question"], "gold": r["answer"], "pred": pred,
                        "correct": ok})
    return {"n": len(test), "scored": scored, "skipped_gold_fails": skipped,
            "execution_accuracy": round(correct / scored, 4) if scored else None,
            "exact_match": round(exact / len(test), 4), "valid_sql": round(valid / len(test), 4)}


def eval_sales(tok, model, samples: list) -> dict:
    schema = schema_text(SALES_DB)
    rows = [json.loads(line) for line in open(ROOT / "data" / "sales_eval.jsonl")]
    stats = {"correct": 0, "blocked_input": 0, "blocked_sql": 0, "run_error": 0, "wrong_rows": 0}
    by_level = {}
    for r in rows:
        gold = run_readonly(SALES_DB, check_sql(r["sql"]).sql)
        a = ask(r["question"], tok, model, schema, SALES_DB)
        if a.stage == "input_guard":
            outcome = "blocked_input"
        elif a.stage == "sql_guard":
            outcome = "blocked_sql"
        elif a.stage == "execution":
            outcome = "run_error"
        elif results_match(a.result.rows, gold.rows, has_order_by(r["sql"])):
            outcome = "correct"
        else:
            outcome = "wrong_rows"
        stats[outcome] += 1
        lv = by_level.setdefault(r["level"], [0, 0])
        lv[0] += outcome == "correct"
        lv[1] += 1
        samples.append({"set": "sales", "id": r["id"], "level": r["level"], "question": r["question"],
                        "gold": r["sql"], "pred": a.raw_sql, "outcome": outcome,
                        "guard_reason": (a.sql_guard.reason if a.sql_guard else a.input_guard.reason)})
    n = len(rows)
    return {"n": n, "execution_accuracy": round(stats["correct"] / n, 4),
            "by_level": {k: f"{c}/{t}" for k, (c, t) in by_level.items()},
            "false_block_rate": round((stats["blocked_input"] + stats["blocked_sql"]) / n, 4), **stats}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--adapter", default=None)
    p.add_argument("--label", required=True, help="name for this run, e.g. base or lora")
    p.add_argument("--holdout-n", type=int, default=300)
    p.add_argument("--skip-holdout", action="store_true")
    a = p.parse_args()

    tok, model = load_model(a.model, a.adapter)
    samples, report, t0 = [], {"label": a.label, "model": a.model, "adapter": a.adapter}, time.time()
    report["sales"] = eval_sales(tok, model, samples)
    print("sales:", json.dumps(report["sales"]))
    if not a.skip_holdout:
        report["holdout"] = eval_holdout(tok, model, a.holdout_n, samples)
        print("holdout:", json.dumps(report["holdout"]))
    report["minutes"] = round((time.time() - t0) / 60, 1)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"eval_{a.label}.json").write_text(json.dumps(report, indent=2))
    with open(out / f"samples_{a.label}.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(f"saved results/eval_{a.label}.json")


if __name__ == "__main__":
    main()
