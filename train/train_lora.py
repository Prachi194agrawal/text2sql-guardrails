"""LoRA fine-tuning of a small instruct model for text-to-SQL. Needs an NVIDIA GPU (Kaggle/Colab T4 is enough).

    python -m train.train_lora --model Qwen/Qwen2.5-0.5B-Instruct --n-train 20000 --out runs/qwen05b-lora

    # full public dataset + our sales-database pairs (python -m data.make_sales_train first)
    python -m train.train_lora --n-train all --sales-train data/sales_train.jsonl --out runs/qwen05b-lora

The base model's weights stay frozen; LoRA adds small trainable matrices (rank 16) to every attention
and MLP projection: 8.8M parameters, 1.75% of the model. Only those are updated. Progress is saved every
1,000 steps in <out>_saves/; if the run stops, the same command continues from the last save.
"""
import argparse
import json
import time
from functools import partial
from pathlib import Path

import torch
from datasets import concatenate_datasets
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from src.data import collate, encode, load_sales_train, load_splits


def _n_train(value: str) -> int | None:
    """--n-train: a number of rows, or 'all' for the whole training split."""
    return None if value.lower() == "all" else int(value)


def last_save(folder: str) -> str | None:
    """The newest checkpoint in folder, or None to start from the beginning."""
    return get_last_checkpoint(folder) if Path(folder).is_dir() else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--n-train", type=_n_train, default=20000, help="rows of sql-create-context, or 'all'")
    p.add_argument("--sales-train", default=None, help="extra pairs for our sales DB, e.g. data/sales_train.jsonl")
    p.add_argument("--sales-repeat", type=int, default=3, help="times each sales pair is shown per epoch")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--out", default="runs/qwen05b-lora")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No NVIDIA GPU found. Run this on Kaggle or Colab with a T4 GPU (see README step 5).")

    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    train, _ = load_splits(n_train=a.n_train)
    n_generic, n_sales = len(train), 0
    if a.sales_train:
        sales = load_sales_train(a.sales_train, repeat=a.sales_repeat)
        n_sales = len(sales)
        train = concatenate_datasets([train.select_columns(["question", "context", "answer"]), sales])
        train = train.shuffle(seed=0)
    print(f"training rows: {n_generic:,} sql-create-context + {n_sales:,} sales "
          f"({a.sales_repeat}x repeat)" if n_sales else f"training rows: {n_generic:,} sql-create-context")
    train = train.map(lambda r: encode(tok, r["context"], r["question"], r["answer"], a.max_len),
                      remove_columns=train.column_names)
    train = train.filter(lambda r: any(l != -100 for l in r["labels"]))   # drop rows cut before the answer

    # fp32 master weights + fp16 autocast: works on a T4 (no bf16 support) without fp16 gradient errors.
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    args = TrainingArguments(
        output_dir=a.out + "_saves", num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=30, logging_steps=25, save_strategy="steps", save_steps=1000, save_total_limit=1, report_to=[],
        fp16=True, remove_unused_columns=False)
    t0 = time.time()
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      data_collator=partial(collate, pad_id=pad_id))
    resume = last_save(a.out + "_saves")
    if resume:
        print(f"continuing from {resume}")
    result = trainer.train(resume_from_checkpoint=resume)

    out = Path(a.out)
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    losses = [(h["step"], round(h["loss"], 4)) for h in trainer.state.log_history if "loss" in h]
    (out / "train_summary.json").write_text(json.dumps({
        "base_model": a.model, "n_train": len(train), "n_generic": n_generic, "n_sales": n_sales,
        "sales_repeat": a.sales_repeat if n_sales else 0, "epochs": a.epochs, "lr": a.lr,
        "lora_rank": a.rank, "lora_alpha": a.alpha, "trainable_params": trainable, "total_params": total,
        "train_loss": round(result.training_loss, 4), "minutes": round((time.time() - t0) / 60, 1),
        "loss_curve": losses,
    }, indent=2))
    print(f"saved adapter to {out / 'adapter'}")


if __name__ == "__main__":
    main()
