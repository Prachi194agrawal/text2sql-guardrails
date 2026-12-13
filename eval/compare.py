"""Print a Markdown table comparing every results/eval_*.json (paste it into your README).

    python -m eval.compare
"""
import json

from src.config import ROOT


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def main():
    files = sorted((ROOT / "results").glob("eval_*.json"))
    if not files:
        raise SystemExit("no results/eval_*.json yet; run eval.eval_sql first")
    print("| Model | Holdout exec. acc. | Holdout valid SQL | Sales DB exec. acc. | Sales easy / medium / hard | Safe questions blocked |")
    print("|---|---|---|---|---|---|")
    for f in files:
        r = json.loads(f.read_text())
        h, s = r.get("holdout", {}), r["sales"]
        lv = s.get("by_level", {})
        print(f"| {r['label']} | {pct(h.get('execution_accuracy'))} | {pct(h.get('valid_sql'))} | "
              f"{pct(s['execution_accuracy'])} | {lv.get('easy', '-')} / {lv.get('medium', '-')} / {lv.get('hard', '-')} | "
              f"{pct(s['false_block_rate'])} |")


if __name__ == "__main__":
    main()
