"""Load the base model (optionally with the LoRA adapter) and generate SQL."""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.prompting import build_messages, extract_sql


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(base: str, adapter: str | Path | None = None, device: str | None = None):
    device = device or pick_device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
        model = model.merge_and_unload()     # fold LoRA weights in: same output, faster inference
    model.to(device).eval()
    return tok, model


@torch.inference_mode()
def generate_sql(tok, model, schema: str, question: str, max_new_tokens: int = 200) -> str:
    prompt = tok.apply_chat_template(build_messages(schema, question), add_generation_prompt=True,
                                     tokenize=False)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    return extract_sql(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
