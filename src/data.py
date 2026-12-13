"""Training data: b-mc2/sql-create-context (~78k question / CREATE TABLE schema / SQL rows,
built from WikiSQL and Spider). Split deterministically by hashing question + schema, so the
same rows are held out every time and no row is in both splits."""
import hashlib

TEST_PERCENT = 2   # ~1.6k held-out rows


def _is_test(row) -> bool:
    h = hashlib.md5((row["question"] + "||" + row["context"]).encode()).hexdigest()
    return int(h, 16) % 100 < TEST_PERCENT


def load_splits(n_train: int | None = None, n_test: int | None = None, seed: int = 0):
    from datasets import load_dataset
    ds = load_dataset("b-mc2/sql-create-context", split="train")
    test = ds.filter(_is_test)
    train = ds.filter(lambda r: not _is_test(r)).shuffle(seed=seed)
    if n_train:
        train = train.select(range(min(n_train, len(train))))
    if n_test:
        test = test.select(range(min(n_test, len(test))))
    return train, test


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
