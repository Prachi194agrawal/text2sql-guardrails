"""Training data: b-mc2/sql-create-context (~78k question / CREATE TABLE schema / SQL rows,
built from WikiSQL and Spider). Split deterministically by hashing question + schema, so the
same rows are held out every time and no row is in both splits."""
import hashlib
import re

import sqlglot

TEST_PERCENT = 2   # ~1.6k held-out rows


def single_quotes(sql: str, context: str) -> str:
    """Most answers in the public data write text as "Pune". Standard SQL (and our SQL guard) reads a
    double-quoted word as a column name, so rewrite it as 'Pune', unless it really is a name in the schema."""
    names = {w.lower() for w in re.findall(r"\w+", context)}
    out, pos = [], 0
    for t in sqlglot.tokenize(sql, read="sqlite"):
        if sql[t.start] == '"' and t.text.lower() not in names:
            out += [sql[pos:t.start], "'" + t.text.replace("'", "''") + "'"]
            pos = t.end + 1
    return "".join(out) + sql[pos:]


def _is_test(row) -> bool:
    h = hashlib.md5((row["question"] + "||" + row["context"]).encode()).hexdigest()
    return int(h, 16) % 100 < TEST_PERCENT


def load_splits(n_train: int | None = None, n_test: int | None = None, seed: int = 0):
    from datasets import load_dataset
    ds = load_dataset("b-mc2/sql-create-context", split="train")
    ds = ds.map(lambda r: {"answer": single_quotes(r["answer"], r["context"])})
    test = ds.filter(_is_test)
    train = ds.filter(lambda r: not _is_test(r)).shuffle(seed=seed)
    if n_train:
        train = train.select(range(min(n_train, len(train))))
    if n_test:
        test = test.select(range(min(n_test, len(test))))
    return train, test


def load_sales_train(path, repeat: int = 1):
    """Our own sales-database pairs (data/sales_train.jsonl, from data/make_sales_train.py) in the same
    columns as sql-create-context. The schema is the exact text the app shows the model. repeat > 1
    shows each pair several times, so ~3k rows are not drowned out by ~76k generic ones."""
    import json

    from datasets import Dataset

    from src.config import SALES_DB
    from src.schema import schema_text
    schema = schema_text(SALES_DB)
    rows = [json.loads(line) for line in open(path)]
    data = [{"question": r["question"], "context": schema, "answer": r["sql"]} for r in rows]
    return Dataset.from_list(data * repeat)


def encode(tok, schema: str, question: str, answer: str, max_len: int):
    """Tokenize one example. Loss is only on the SQL answer: prompt tokens get label -100."""
    from src.prompting import build_messages
    prompt = tok.apply_chat_template(build_messages(schema, question), add_generation_prompt=True,
                                     tokenize=False)
    full = tok.apply_chat_template(build_messages(schema, question, answer), tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template puts the answer somewhere unexpected; prompt masking would be wrong")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids[:max_len], "labels": labels[:max_len]}


def collate(batch, pad_id: int):
    import torch
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}
