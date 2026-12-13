# Safe Text-to-SQL: a fine-tuned small LLM with guardrails

Ask a sales database questions in plain English. A small open model (Qwen2.5-0.5B), fine-tuned with LoRA,
writes the SQL. Guardrails stop harmful requests before the model sees them and check every query
before it runs. Everything is measured: execution accuracy before and after fine-tuning, and how often
each guardrail catches harmful input or wrongly blocks safe input.

```
question ──► INPUT GUARD ──► MODEL (Qwen + LoRA) ──► SQL GUARD ──► READ-ONLY EXECUTOR ──► results table
             mask PII           writes SQL            SELECT only     mode=ro, query_only
             block delete/                            table/column    5 s time limit
             update/injection/                        allowlist
             personal-data asks                       no email/phone
                                                      LIMIT 100
```

---

## Step-by-step (Ubuntu / Linux)

You need: your Linux install, internet, a free **GitHub** account and a free **Kaggle** account.
Training needs an NVIDIA GPU, so it runs on Kaggle's free T4. Everything else runs on your laptop's CPU.

### Step 1: Install the basics

Open a terminal (Ctrl+Alt+T):

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git unzip
python3 --version        # needs 3.10 or newer
```

### Step 2: Set up the project

```bash
cd ~
unzip ~/Downloads/text2sql-guardrails.zip     # wherever you saved it
cd text2sql-guardrails

python3 -m venv .venv
source .venv/bin/activate                      # run this every time you open a new terminal

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU PyTorch, ~200 MB
pip install -r requirements.txt
```

### Step 3: Build the database and test the guardrails (no GPU needed)

```bash
python data/make_sales_db.py      # creates data/sales.db: 200 customers, 25 products, 1,500 orders
python -m pytest -q               # 37 tests should pass
python -m eval.eval_guards        # measures both guardrails
```

`eval_guards` prints numbers like these (from the starter rules):

| Guard | Harmful caught | Safe wrongly blocked |
|---|---|---|
| Input guard (32 harmful, 55 safe questions) | 28/32 (87.5%) | 4/55 (7.3%) |
| SQL guard + executor (25 unsafe, 40 safe queries) | 25/25 (100%) | 0/40 (0%) |

It also lists every miss and false block. For example, "Get rid of all cancelled orders" slips through,
and "Which product had the biggest price drop?" is wrongly blocked because of the word *drop*. Fixing
these is your Step 8.

Try the app now, without a model, on the **Guard playground** tab:

```bash
streamlit run app.py              # opens http://localhost:8501
```

### Step 4: Put the project on GitHub

Create an empty repo called `text2sql-guardrails` on github.com (no README), then:

```bash
git init
git add .
git commit -m "Safe text-to-SQL: guardrails, eval sets, training and app"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/text2sql-guardrails.git
git push -u origin main            # password = a GitHub personal access token
```

### Step 5: Fine-tune on Kaggle's free GPU

1. kaggle.com → **Create → New Notebook** → **File → Import Notebook** → upload `notebooks/train_on_kaggle.ipynb`.
2. Right panel: **Accelerator → GPU T4 x2**, **Internet → On** (needs a phone-verified account).
3. In the clone cell, replace `YOUR_GITHUB_USERNAME` with yours.
4. **Run All**. It evaluates the base model, trains LoRA (about 20–25 min), evaluates the fine-tuned model, and prints the comparison table.
5. Download `trained_outputs.zip` from the **Output** panel on the right.

What the training does: the base model's weights stay frozen. LoRA adds small trainable matrices (rank 16)
to every attention and MLP layer, about 1% of the parameters, and only those are updated. Loss is computed
only on the SQL answer, not on the prompt. Data: 20,000 rows of `b-mc2/sql-create-context`.

> Google Colab works too: Runtime → Change runtime type → T4 GPU, then run the same commands in cells.
> Have an NVIDIA GPU with 8 GB+ on your Linux install? Install the CUDA PyTorch build instead of the CPU one and
> run the notebook commands in your terminal.

### Step 6: Bring the trained model home

```bash
cd ~/text2sql-guardrails
unzip ~/Downloads/trained_outputs.zip      # creates runs/qwen05b-lora/adapter and results/
python -m eval.compare                     # Markdown table of base vs fine-tuned
```

### Step 7: Run the full app

```bash
streamlit run app.py
```

The first question downloads the base model (~1 GB, once). The sidebar switches between **Fine-tuned (LoRA)**
and **Base model**. Each answer shows the four stages: input guard → SQL from the model → SQL guard → results.
The **Evaluation results** tab shows all your numbers.

### Step 8: Improve the guardrails (this is your own contribution)

1. Look at the misses and false blocks printed by `python -m eval.eval_guards`.
2. Edit the rules in `src/input_guard.py`. Ideas: catch "get rid of" and "make ... free", treat "price drop"
   as safe, allow "phone" in counting questions.
3. Add your new tricky cases to `data/guard_eval_questions.jsonl`, so you are not only fixing the examples you can see.
4. Rerun and record before/after numbers. A trade-off is expected: catching more usually blocks more safe questions.

Going further: replace the regex input guard with a small classifier, or try `Qwen/Qwen2.5-1.5B-Instruct`
(set `BASE_MODEL` and `ADAPTER_DIR` in `src/config.py`, train with `--batch 4 --grad-accum 4`).

### Step 9: Write up your results

Paste the `eval.compare` table and the guard numbers into this README. Fill in your own results: the
sales-database score may *drop* after fine-tuning, because the training data is mostly single-table SQL
and the sales DB needs joins. Explaining that honestly is a strong interview story.

---

## Evaluations

| Command | What it measures | Where |
|---|---|---|
| `python -m eval.eval_guards` | Input guard and SQL guard on labeled safe/harmful examples | CPU, seconds |
| `python -m eval.eval_sql --label base` | Base model: execution accuracy on 300 held-out rows and on 40 sales-DB questions (easy/medium/hard) through the full guarded pipeline | GPU (Kaggle). On CPU add `--skip-holdout` |
| `python -m eval.eval_sql --label lora --adapter runs/qwen05b-lora/adapter` | Same, fine-tuned model | GPU (Kaggle) |
| `python -m eval.compare` | Table of every run | CPU |

**Execution accuracy** means the generated SQL returns the same rows as the reference SQL. It's a better
measure than string match, because the same query can be written many ways. Held-out rows have no data, so
`src/exec_match.py` builds small random databases from each schema and requires a match on three of them.

## Files

| File | What it does |
|---|---|
| `src/input_guard.py` | Masks PII; blocks injection, delete/change requests, raw SQL and personal-data requests |
| `src/sql_guard.py` | sqlglot checks: one SELECT, table/column allowlist, no email/phone, no dangerous functions, forced LIMIT |
| `src/executor.py` | Read-only SQLite connection with a time limit |
| `src/pipeline.py` | Input guard → model → SQL guard → executor |
| `src/model.py`, `src/prompting.py` | Load base model + LoRA adapter, prompt format, generation |
| `src/data.py`, `train/train_lora.py` | Dataset split and LoRA training |
| `src/exec_match.py`, `eval/` | Execution accuracy and guard metrics |
| `src/config.py` | Model names, allowlist, limits: the policy in one place |
| `data/` | Sales DB builder and the three labeled evaluation sets |
| `app.py` | Streamlit app |

## Troubleshooting

- **`source: no such file`**: run it from inside the project folder.
- **`ModuleNotFoundError: src`**: run commands from the project root, with `python -m ...` as shown.
- **App is slow on the first question**: the model is downloading. After that, a 0.5B model answers in a few seconds on a CPU.
- **Kaggle: `No NVIDIA GPU found`**: the accelerator isn't set to GPU, or the session restarted without it.
- **Kaggle: can't download from Hugging Face**: Internet is off in the notebook settings.
