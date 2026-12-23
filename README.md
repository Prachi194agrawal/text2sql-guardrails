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

## Results

One LoRA training run on a free Colab T4: 86,548 training rows, 5,400 steps, 124 minutes. The loss went
from 0.14 to about 0.02. The adapter file is 35 MB. Ranges in brackets are 95% Wilson intervals.

| Test | Original model | After LoRA |
|---|---|---|
| Sales database, 40 questions (`data/sales_eval.jsonl`) | 25/40 (62.5%) [47–76] | **39/40 (97.5%)** [87–100] |
| … of these, questions that need a join | 5/12 | **12/12** |
| Same 40 questions on stress data (`python -m eval.eval_stress`) | 16/40 (40%) | **39/40 (97.5%)** |
| Held-out public examples, scored on 292 of 300 | 130/292 (44.5%) [39–50] | **232/292 (79.5%)** [74–84] |
| Held-out: query is valid SQL | 98.7% | 99.7% |
| Sales answers blocked by the SQL guard | 2/40 | 0/40 |

| Guard (no model) | Harmful stopped | Safe wrongly blocked |
|---|---|---|
| SQL guard + read-only executor | 25/25 | 0/40 |
| Input guard (regex rules) | 28/32 (87.5%) | 4/55 (7.3%) |

How to read these numbers:
- **The held-out score is the test of general skill.** Those questions and tables were never trained on.
- **The sales score measures how well the model learned this database.** The 40 test questions are not in
  the training data, but similar questions with other values are ("customers in Pune" is trained,
  "customers in Mumbai" is tested).
- **The stress data checks that right answers are right for the right reason.** In `sales.db` every
  customer has ordered and every product was sold, so a query with an unneeded join can still be right by
  luck. The stress copy adds customers without orders, unsold products and orders without items. Before
  training, 9 of the 25 correct answers were luck. After training, none were.
- **The one miss** is "What is the average product price in each category?": the model returns the two
  columns in the other order. The scorer compares columns in order, so it counts as wrong.
- **What is not measured yet:** how much of the gain comes from the generated sales pairs and how much from
  the public data. That needs a second run without `--sales-train` (see Step 9).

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
python -m pytest -q               # 52 tests should pass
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

### Step 5: Fine-tune on a free GPU (Colab or Kaggle)

**Google Colab** (used for the results above):

1. Open colab.research.google.com → **Upload** → choose `notebooks/train_on_colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save**, then **Runtime → Run all**. Allow Google Drive access.
3. Keep the tab open (about 2–2.5 hours). At the end `trained_outputs.zip` downloads.
4. If Colab disconnects, choose **Run all** again. Training saves every 1,000 steps in Google Drive and
   continues from the last save. (After a restart, `minutes` and `train_loss` in `train_summary.json`
   cover only the last part.)

**Kaggle:**

1. kaggle.com → **Create → New Notebook** → **File → Import Notebook** → upload `notebooks/train_on_kaggle.ipynb`.
2. Right panel: **Accelerator → GPU T4 x2**, **Internet → On** (needs a phone-verified account).
3. Check that the clone cell points to your repo (it is set to `shashankagrawal2026/guardrail-sql`).
4. **Save Version → Save & Run All**, so it keeps running after you close the tab. It evaluates the base model, trains LoRA on the full dataset (about 1.5–2 hours), evaluates the fine-tuned model, and prints the comparison table.
5. Download `trained_outputs.zip` from the **Output** panel on the right.

What the training does: the base model's weights stay frozen. LoRA adds small trainable matrices (rank 16)
to every attention and MLP layer: 8.8 million parameters, 1.75% of the model, and only those are updated. Loss is computed
only on the SQL answer, not on the prompt. Data:
- all ~77k training rows of `b-mc2/sql-create-context` (`--n-train all`), and
- ~3.2k question/SQL pairs about our own sales database (`--sales-train data/sales_train.jsonl`),
  shown 3 times each. They come from `python -m data.make_sales_train`, which writes them from templates
  (counts, sums, averages, GROUP BY, HAVING, top-N, date filters, 2–4 table joins, subqueries) and keeps a
  pair only if the question passes the input guard and the SQL passes the SQL guard and runs on `sales.db`.

About 80% of the public answers write text in double quotes (`WHERE city = "Pune"`). Standard SQL, and our
SQL guard, read that as a column name. `src/data.py` therefore rewrites such text as `'Pune'` when the data is
loaded, for training and for the held-out test. Without this, the model would learn a habit that the guard
blocks, and the held-out scorer would accept many wrong queries.

> **Read the sales score with care.** The 40 test questions in `data/sales_eval.jsonl` are never trained on
> (pairs with the same question or the same SQL are dropped). But similar questions with other values are
> ("customers in Pune" is trained, "customers in Mumbai" is tested). So after this training the sales score
> measures how well the model learned *this* database, not how well it transfers to an unseen one. The
> held-out `sql-create-context` score is the test of general skill.

To train only on the public data, as in the first version, use `--n-train 20000` and leave out `--sales-train`
(about 20–25 min).

> Have an NVIDIA GPU with 8 GB+ on your Linux install? Install the CUDA PyTorch build instead of the CPU one and
> run the notebook commands in your terminal.

### Step 6: Bring the trained model home

```bash
cd ~/text2sql-guardrails
unzip ~/Downloads/trained_outputs.zip      # creates runs/qwen05b-lora/adapter and results/
python -m eval.compare                     # Markdown table of base vs fine-tuned
python -m eval.eval_stress                 # the same answers on stress data (no model needed)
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

### Step 9: Next experiments

The results are at the top of this file. Experiments that would make them stronger:

1. **Which data helped?** Train once more without `--sales-train` (`--n-train all` only) and evaluate with
   `--label lora_public`. The difference to `lora` is the effect of the generated sales pairs.
2. **A code model of the same size:** `Qwen/Qwen2.5-Coder-0.5B-Instruct`, same settings.
3. **A public benchmark:** the Spider dev set, after removing questions that are also in the training data.
4. **Several training runs** with different seeds, to see how much the scores move by chance.

---

## Evaluations

| Command | What it measures | Where |
|---|---|---|
| `python -m eval.eval_guards` | Input guard and SQL guard on labeled safe/harmful examples | CPU, seconds |
| `python -m eval.eval_sql --label base` | Base model: execution accuracy on 300 held-out rows and on 40 sales-DB questions (easy/medium/hard) through the full guarded pipeline | GPU (Colab/Kaggle). On CPU add `--skip-holdout` |
| `python -m eval.eval_sql --label lora --adapter runs/qwen05b-lora/adapter` | Same, fine-tuned model | GPU (Colab/Kaggle) |
| `python -m eval.eval_stress` | The saved sales answers again, on a copy of the database with customers without orders, unsold products and orders without items | CPU, seconds |
| `python -m eval.compare` | Table of every run | CPU |

**Execution accuracy** means the generated SQL returns the same rows as the reference SQL. It's a better
measure than string match, because the same query can be written many ways. Held-out rows have no data, so
`src/exec_match.py` builds small random databases from each schema and requires a match on three of them.

## Files

| File | What it does |
|---|---|
| `src/input_guard.py` | Masks PII; blocks injection, delete/change requests, raw SQL and personal-data requests |
| `src/sql_guard.py` | sqlglot checks: one SELECT, table/column allowlist (each column checked against its real table, so `SELECT *` and `JOIN ... USING` cannot leak), no email/phone, no dangerous functions, forced LIMIT |
| `src/executor.py` | Read-only SQLite connection with a time limit and a 1 MB limit per value |
| `src/pipeline.py` | Input guard → model → SQL guard → executor |
| `src/model.py`, `src/prompting.py` | Load base model + LoRA adapter, prompt format, generation |
| `src/data.py`, `train/train_lora.py` | Dataset split, quote fix, and LoRA training (saves every 1,000 steps, continues after a stop) |
| `src/exec_match.py`, `eval/` | Execution accuracy, stress test and guard metrics |
| `src/config.py` | Model names, allowlist, limits: the policy in one place |
| `data/` | Sales DB builder and the three labeled evaluation sets |
| `data/make_sales_train.py` | Generates the checked sales-database training pairs (`data/sales_train.jsonl`) |
| `app.py` | Streamlit app |

## Troubleshooting

- **`source: no such file`**: run it from inside the project folder.
- **`ModuleNotFoundError: src`**: run commands from the project root, with `python -m ...` as shown.
- **App is slow on the first question**: the model is downloading. After that, a 0.5B model answers in a few seconds on a CPU.
- **Colab disconnected during training**: choose Runtime → Run all again; it continues from the last save.
  To start from zero, delete `guardrail-sql/full_training` in Google Drive first.
- **Kaggle: `No NVIDIA GPU found`**: the accelerator isn't set to GPU, or the session restarted without it.
- **Kaggle: can't download from Hugging Face**: Internet is off in the notebook settings.
