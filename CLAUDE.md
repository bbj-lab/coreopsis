# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

## What this is

Coreopsis is the **federated** component of a three-library modeling ecosystem
for training generative event models (GEMs) on tokenized electronic health
records (EHRs):

- ☕️ [cocoa](https://github.com/bbj-lab/cocoa) — configurable collation &
  tokenization
- 🦜 [cotorra](https://github.com/bbj-lab/cotorra) — configurable (non-federated)
  training & inference
- 🌼 coreopsis — _this library_, federated training via
  [Flower](https://flower.ai)

Coreopsis is thin: it wires cotorra's `Trainer` into Flower's client/server apps
and defers all model, collation, tokenization, and scoring logic to cocoa and
cotorra. When debugging model behavior, the code you need is usually in the
sibling `../cotorra` / `../cocoa` checkouts, not here.

Differential privacy (`TrainerDP`, server-side fixed clipping) was supported
through commit `042f7d2` and removed in `363e5f7`; `cotorra.trainer_dp` still
exists upstream but coreopsis no longer touches it.

## Environment

- `.venv` in the repo root holds the virtualenv, made by `uv sync` from
  `uv.lock`, with the package installed **editable**. Activate with
  `. .venv/bin/activate`. The venv is uv-made and has no `pip` of its own, so a
  bare `pip` after activating falls through to whatever `pip` is on `PATH`.
- `cocoa-tokenizer` and `cotorra` come from the sibling checkouts `../cocoa` and
  `../cotorra`, installed editable via `[tool.uv.sources]` in `pyproject.toml`,
  so the three repos must sit side by side. Only uv reads that table; plain
  `pip install -e .` ignores it and pulls the PyPI releases, whose `typer>=0.26`
  conflicts with Flower 1.18's `typer<0.13`. That same `typer<0.13`, with
  `click<8.2`, holds `huggingface_hub` at 1.13 and so `transformers` at 5.17,
  which still clears cotorra's `>=5.5.4`. `clifpy` is pinned to `2.1.0`. The
  local `.venv` can drift from all of this — check `uv pip list` before chalking
  odd behavior up to a code change.
- `uv sync` installs the lock exactly. On Linux its torch 2.15.0 is PyPI's CUDA
  13.2 build, which needs an NVIDIA driver ≥ 580. The fallback,
  `uv pip install -e . --torch-backend cu128`, resolves outside the lock and
  stops at torch 2.11.0, the newest cu128 build. On a login node, name the
  backend: `auto` finds no GPU there and picks CPU builds.
- The lock records each sibling's whole `requires-dist`, extras included. Any
  change to `../cocoa`'s or `../cotorra`'s dependencies, even to an extra
  coreopsis never installs, makes `uv sync --locked` fail, and plain `uv sync`
  rewrite `uv.lock`, until `uv lock` is rerun and committed. uv 0.13 catches
  this; 0.9.5 (randi's) doesn't.

## Common commands

```bash
# format + lint (ruff, line-length 88, rules E/F/I, E731 ignored)
ruff format .
ruff check . --fix

# run federated training (the primary entrypoint; wraps `flwr run`)
coreopsis run .                    # default federation ("standard")
coreopsis run . local              # named federation; cpu-only, for smoke tests
coreopsis run . standard --stream \
  --run-config "'num-server-rounds'=10 'datasets'='[\"MIMIC-2.1-icu\"]'" \
  --federation-config "options.num-supernodes=1"   # one supernode per dataset
```

Nothing is printed while a run proceeds unless `--stream` is passed.

There is no test suite. `coreopsis` is a passthrough wrapper around the Flower
CLI (`build`, `install`, `log`, `ls`, `run`, `stop`, …) with a custom help
string; all subcommands are Flower's.

## Configuration lives in two places

1. **`pyproject.toml`** `[tool.flwr.app.config]` — top-level federated run
   parameters: `datasets` (JSON array, one client partition per entry),
   `fed-strategy` (`FedAvg`/`FedAvgM`/`FedAdam`), `num-server-rounds`,
   `evaluate-every` (the aggregate is evaluated every that many rounds, and after
   the last; default 10), and the `processed-data-dir` / `output-home` /
   `training-config` paths. Federations (`local`/`minimal`/`standard`) under
   `[tool.flwr.federations]` set supernode count and CPU/GPU resources (`minimal`
   and `standard` are currently identical; `local` is the cpu-only one). Override
   any of these at the CLI with `--run-config` / `--federation-config`. RUNME
   does not read the `datasets` table: it globs `data-raw/*-2.1-icu` and passes
   that list, then its `-agg` twin (each with a matching `num-supernodes`),
   through `run_federated.sh` in two separate runs, so the table only governs
   runs launched by hand. Two things that bite: `options.num-supernodes` must
   equal `len(datasets)`, and nothing checks it — clients index into that list by
   `partition-id`, so too few supernodes silently drops the trailing datasets and
   too many raises `IndexError`; and the server initializes from the **last**
   entry, while RUNME learns the tokenizer from `ref` (`MIMIC-2.1-icu`).
   `server_app.py` also reads `fraction-fit` / `fraction-evaluate` from the run
   config, but neither is declared in the table, so both stay at their `1.0`
   default until you add them there.
2. **`src/coreopsis/config/*.yaml`** — the cotorra/cocoa configs (`collation`,
   `tokenization`, `winnowing`, `training`, `extraction`, `scoring`). There is a
   single training config, `training.yaml`, used both by the per-dataset
   `cotorra tune` runs and by federated runs (it is the `pyproject.toml` default,
   and `run_federated.sh` passes it explicitly). It defines a small
   Llama-3.2-1B–derived model (hidden size 1024, 9 layers, 8 heads,
   `max_seq_len` 4096) plus HF `training_args`, and sets `custom_loss: false`.
   - `n_epochs: 10` is cotorra's, not hf's: the `Loader` repeats the training
     split that many times before shuffling and packing it, while hf's
     `num_train_epochs` stays 1. One `train()` call is therefore ten passes.
   - It evaluates every 1/10th of training but saves no checkpoints
     (`save_strategy: "no"`, quoted because OmegaConf reads YAML 1.1, where a
     bare `no` is false). hf allows `load_best_model_at_end` only with
     checkpoints, so it is off: `cotorra train`/`tune` save the final weights as
     `mdl-cotorra`, and federated clients return their final weights. Optuna
     scores a trial by its **last** evaluation either way, since hf overwrites
     the objective at each one. Until 2026-12-11 it saved every 1/10th and loaded
     the best checkpoint by `eval_loss`; federated clients then wrote their
     `checkpoint-<step>` dirs into the shared `output-home`, where concurrent
     clients' could collide.
   - Federated clients depart from it in two `training_args`, set by `FIT_ARGS`
     in `client_app.py` rather than in the yaml, which `cotorra tune` shares:
     `eval_strategy: "no"`, since no checkpoint rides on those evaluations and
     ten passes over a client's tuning split per round cost more than its
     training (Amsterdam's tuning split is 39% the size of its train split); and
     `warmup_steps: 0.05`, which hf reads, below 1, as a fraction of the run, so
     each round warms up over its first 5% of steps.
   - Under transformers 5, `from_config` takes its dtype from the base
     `meta-llama/Llama-3.2-1B` config, so the model is built and trained in
     **bf16** (weights and optimizer state; `bf16` mixed precision stays
     commented out), whereas transformers 4.45 built it in fp32. Runs from before
     the bump are not numerically like-for-like; `dtype: float32` under
     `model_args` restores fp32.

   In cotorra, `time_based_rope` is toggled by the mere **presence** of the key
   (see `Trainer.collate_fn` / `Extractor.collate_fn`). `training.yaml` and
   `extraction.yaml` both set it, with the same `sec_per_pos_id: 300`, so current
   models train and extract with matching time-derived position ids. It entered
   `training.yaml` in `d3e3a30`; models trained before that used plain sequential
   ids, so extracting them with this `extraction.yaml` is a train/extract
   mismatch worth confirming before interpreting a result.

## Architecture

Flower runs a simulation with one **server** and N **clients** (one per dataset
in `datasets`).

- [src/coreopsis/server_app.py](src/coreopsis/server_app.py) — `server_fn` builds
  the initial model via cotorra's `Trainer.model_init()` (on the **last** dataset
  in `datasets`) and selects a `Save*` strategy by name. `FedAvgM` additionally
  gets a hardcoded `server_learning_rate=1.0` / `server_momentum=0.5`.
- [src/coreopsis/client_app.py](src/coreopsis/client_app.py) — `FlowerClient`
  wraps a cotorra `Trainer`; the client picks its dataset by indexing `datasets`
  with `node_config["partition-id"]`. **A fresh client is created every round.**
  Each round applies a cosine-decayed learning rate and trains on a single
  **shard** of the (`n_epochs`-fold repeated) training set
  (`num_shards = num-server-rounds`, `index = round-1`), so the loader's passes
  over the data are spread across all rounds; the loader's fixed seed gives every
  round the same shuffle, so the rounds' shards partition it. Because the
  `Trainer` is rebuilt each round, the decay multiplies the config's
  `learning_rate` rather than compounding, and each round starts a fresh AdamW
  and its own hf schedule. That schedule is hf's default (the config sets none):
  linear from the round's cosine peak to zero, after the warmup `FIT_ARGS` adds,
  so the rate across a run is a sawtooth under the cosine, and its sum about half
  that of a single-site fit at the same base rate (except at one round, which is
  that fit's schedule plus the warmup). Every client takes 10/`num-server-rounds`
  epochs of its own data per round, so local steps scale with site size (at 30
  rounds, ~2k for Amsterdam, ≤165 for the sites under 8.1M tokens), and FedAvg
  then weights each client by `len(shard)` again: to first order the aggregate
  weights sites by size squared, not size, whatever the number of rounds. Both
  `fit` and `evaluate` end in a `finally: self._release()`, which is
  **load-bearing**, not hygiene. cotorra hands hf's `Trainer` its own bound
  `collate_fn`/`model_init` as `data_collator`/`model_init`, so the two objects
  hold each other and refcounting alone never frees the model hf put on the GPU;
  the GPU fills up within a round or two if that cycle survives. With accelerate
  < 1.5 there was a second retainer: `GradientState` keeps `_shared_state` on the
  **class**, and `train()` left this round's dataloader (whose collate_fn is that
  same bound method) in its `dataloader_references`, so a process-global pinned
  weights, grads, and optimizer state, ~1.3 GB per client. From 1.5 on (now the
  floor) those references are weakrefs and `active_dataloader` is a read-only
  property derived from them. Assigning to it raises, and because `_release` runs
  in a `finally`, the exception replaces the round's result — the old
  `gs.active_dataloader = None` did exactly that until it was removed. `_release`
  still calls `accelerator.free_memory()` and resets `dataloader_references`,
  which now only drops dead weakrefs.

  One `ClientAppActor` serves **every** client whenever
  `client-resources.num-gpus` is the whole device (Ray can then schedule only one
  actor), so all datasets × both fit and evaluate share one process and one
  allocator. `_release` logs `released <id> (pid=N), X.XX GiB still allocated`;
  that number should stay flat near zero, and a climbing one means a new
  retainer. Verified by driving several trainers back to back on CPU and counting
  live `LlamaForCausalLM` objects after each (re-checked on accelerate 1.16 /
  transformers 5.17, where the count stays at zero even without the
  `GradientState` reset) — the reference graph is device-independent, so this is
  testable without a GPU. `server_fn` breaks the same cycle after `model_init()`.

- [src/coreopsis/save_model_strategy.py](src/coreopsis/save_model_strategy.py) —
  `SaveModelMixin` composes with any Flower strategy to snapshot the aggregated
  model after each round, yielding `SaveFedAvg`/`SaveFedAvgM`/`SaveFedAdam`
  (looked up as `Save{fed-strategy}` in the server). Snapshots land in
  `output-home/coreopsis-round-<N>` as HF `save_pretrained` dirs; that name is
  what RUNME's (currently commented-out) scoring loop consumes as `--model-home`.
  Its `configure_evaluate` hands Flower no clients except every `evaluate-every`
  rounds and at the last, and Flower skips evaluation in a round given none, so
  the run's distributed losses list only those rounds.
- [src/coreopsis/task.py](src/coreopsis/task.py) — weight (de)serialization
  to/from numpy (`get_weights`/`set_weights`; weights travel as float32, since
  numpy has no bf16) and `unpack_context` (resolves config/data/output paths from
  the Flower `Context`).

## End-to-end pipeline

[RUNME.sh](RUNME.sh) is the full driver run on the cluster (SLURM, plus GNU
`parallel`); it is the source of truth for how data flows through the ecosystem.
It is a transcript, not an idempotent script — the `sbatch` steps fan out
asynchronously, so the later stages assume the earlier jobs have finished. The
live steps are:

1. `recipes/preprocessing.py` carves the ICU cohort out of the CLIF 2.1 data
   (`bbj-lab/data/CLIF/<h>-2.1-procd` on the cluster share) for `Amsterdam`,
   `eICU`, `MIMIC`, `NU`, `RUSH`, and `UCMC`: each patient's first
   hospitalization at age ≥18, ≥24h long, with an ICU stay starting in the first
   24h. NU and eICU are split by the hospital of that first ICU stay, keeping
   hospitals with ≥1000 patients, into `data-raw/<hospital>-2.1-icu`
   (`nu_<hosp>`, `eicu-<id>`); the others go to `data-raw/<h>-2.1-icu`. Given
   dataset names as arguments (e.g. `eicu-420-2.1-icu`), it rebuilds only those;
   RUNME passes none.
2. RUNME globs `data-raw/*-2.1-icu` for its dataset list (44 datasets), then
   `cocoa collate` → `cocoa tokenize` (tokenizer learned on `ref=MIMIC-2.1-icu`,
   applied to the rest) → `cocoa winnow` → `cocoa combine-datasets` (builds
   `processed/all-2.1-icu`). `winnowing.yaml` sets a 24h `threshold` and a 24h
   `horizon_after_threshold_s`, so the task is "from the first day, predict what
   happens in the next"; the `*_past` / `*_future` columns in
   `*_for_inference.parquet` are that split. Each dataset also gets an
   agglomerated-vocab twin, `processed/<ds>-agg`, built from the same collation:
   its vocabulary starts as `ref`'s, each other dataset in turn keeps every word
   so far at its token and appends the words new to its training split, and every
   `-agg` dataset (`ref`'s included) is then retokenized against the finished
   vocabulary, `processed/vocab-2.1-icu-agg.yaml`, so all share one vocabulary
   size but keep their own bins. The twins are winnowed and combined like the
   originals, into `processed/all-2.1-icu-agg`; `combine-datasets` warns there
   that the `tokenizer.yaml` files differ, which is expected (they share their
   lookup, not their bins or counts). Since the chain feeds the shared
   vocabulary, changing any dataset's training split means rebuilding every
   `-agg` dataset and `all-2.1-icu-agg`.
3. `cotorra tune` on all 90 datasets: each of the 44 plus `all-2.1-icu`, in both
   versions (SLURM, [recipes/run_tuning.sh](recipes/run_tuning.sh): `bbjq` /
   `bbj_priority`, 1 GPU and a 3-day limit per job, `training.yaml` →
   `output/<dataset>/`, logging to `logs/tuning-<dataset>-<jobid>.stdout`). The
   jobs draw on the same 4-GPU `bbj_priority` cap as step 4's runs.
4. Two federated runs over all the globbed datasets, FedAvg for 100 rounds each
   (at 30, the largest sites took ~1–2k local steps between averages): one over
   `processed/<ds>` → `output/c-fedavg100/`, and one over the agglomerated-vocab
   `-agg` versions → `output/c-fedavg100-agg/` (SLURM,
   [recipes/run_federated.sh](recipes/run_federated.sh), which logs to
   `logs/federated-<run>.log`; `num-supernodes` = number of datasets).
   `bbj_priority` caps the whole QOS at 4 GPUs, so each run gets 2 and the two
   can run side by side, each GPU serving one client at a time. RUNME submits
   every federated run through its `fed_run <strategy> <rounds> <suffix>`, which
   names the run `c-<strategy, lowercased><rounds><suffix>`.
5. `recipes/demographics.py`, which reads the dataset list from `dsets_csv` in
   the environment.

Everything after that is commented out. The round ablation
(`c-fedavg{1,5,10,30,50}`, from RUNME's `ablation_rounds`) and the strategy
ablation (`c-fed{avgm,adam}100`, at the main runs' 100 rounds) call `fed_run`
once per version. Rep-based scoring submits one SLURM job per site and version
([recipes/run_scoring.sh](recipes/run_scoring.sh), 88 jobs). Each job scores the
site's held-out data with all 53 models of its version: the 44 site models (its
own plus the cross-site transfers), the pooled `all-2.1-icu` model, and the 8
federated ones. `cotorra extract` names its files after the model dir's last
component, which models share (`mdl-cotorra`, `coreopsis-round-<N>`), so each
model writes to its own dir, `processed/<ds>/mdl-<model's output dir>/`. That dir
holds symlinks to the site's `tokenizer.yaml` and `*_for_inference.parquet`,
which the scorer reads from beside the features; copies for every model would run
to hundreds of GB. The jobs skip models that aren't trained yet or are already
scored, so the block can be rerun as models land; delete a model's dir to rescore
it. The baseline is Luke Solo's LightGBM-EHR in cotorra
(`cotorra baseline-score --baseline lightgbm-ehr`), submitted as one CPU job per
site ([recipes/run_baseline.sh](recipes/run_baseline.sh): `tier2q`, 16 CPUs, a
2-day limit, 44 jobs). It fits on the site's own train split, searching 50 trials
per outcome over per-code statistics of the `meds.parquet` rows before the
threshold and over LightGBM's parameters, and selects by AUROC on the tuning
split. It writes the scores, each outcome's trials and its ensemble to
`processed/<ds>/bl-lightgbm-ehr/`, and saves nothing until every outcome is done.
Its inputs (`meds.parquet`, and each inference table's subjects, cut times and
labels) are identical in the two versions, so it runs only on the plain datasets.
The scorer refits on every run, so a transfer or pooled baseline would repeat the
search for every site pair. It replaced `recipes/baselines.py`, which RUNME no
longer runs. `postprocessing` → `tokenwise` → `plotting` → `analyze-site-data`
still target the earlier three-site experiment (`mimic-icu`, `ucmc-icu`,
`nu-icu`). They expect models the current RUNME does not produce: `c-<ds>` (site
models are now plain `<ds>`, scored as `mdl-<ds>`), `c-<ds>-NNN` data-fraction
sweeps, `cxxx-<ds>-005` (`GEM-*`) runs, `c-fed{avgm,adam}10`, and the
leave-one-site-out `c-fedavg10-{mc,mn,cn}`. `demographics.py` also still uses the
old names `all` and `ucmc-icu`, which have no `processed/` dirs under v2.1 naming
(`all-2.1-icu`, `UCMC-2.1-icu`), and labels datasets by splitting on `-icu-`,
which v2.1 names don't contain, so it needs updating before it can finish.

`postprocessing.py` writes one bootstrap-CI table per experiment as
`{exp}-{roc,pr}.csv`, where `{exp}` is `tkwz` (per-token), `xfer` (cross-site
transfer), `mthd` (fed strategy), `rnds` (round sweep), or `frac` (data-fraction
sweep plus the leave-one-site-out fed models), and prints LaTeX versions; the CI
cells are numpy `[lo hi]` strings, and the point estimates in the tables and
figures are CI midpoints. `baselines.py`, no longer run by RUNME, writes LR/LGBM
baselines over token presence/counts, at default settings, as `bl-*.csv`, which
`tokenwise.py` still expects; it combines them with `tkwz` into
`{metric}-by-token.csv`, and `plotting.py` makes plotly PDFs. The evaluated
outcomes are the tokenizer-vocabulary tokens matching `tokens_of_interest` in
`scoring.yaml` (12 patterns: `RESP//imv`, `DSCG//expired`, and ten
`LABEL//*_init`).

`recipes/` scripts are one-off analysis/plotting utilities, not part of the
installed package. All of them read and write the cluster share directly
(`/gpfs/data` on `cri*` nodes, else `/mnt`, + `bbj-lab/users/burkh4rt`), not the
repo's symlinks, except `time-of-outcome.py`, which works out of `~/Downloads`
and isn't referenced by RUNME. `baselines.py`, `postprocessing.py`, and
`demographics.py` take their dataset list from the `dsets_csv` environment
variable RUNME exports. The `run_*.sh` SLURM wrappers (`run_tuning.sh`,
`run_federated.sh`, `run_scoring.sh`, `run_baseline.sh`) are the exception to the
above: RUNME submits them from the repo root, and they work through its relative
paths.

## Conventions

- Data directories (`data-raw/`, `processed/`, `output/`, `logs/`, `wandb/`) are
  typically symlinks to shared cluster storage; create `logs/` before running.
  `.gitignore` covers `processed/`, `output/`, and `wandb/` but **not**
  `data-raw/` or `logs/` (only `*.log`, so the SLURM `*.stdout` files are
  untracked-but-visible).
- Weights & Biases logging is currently **off**: `training.yaml` sets
  `report_to: none`. Both SLURM scripts export `WANDB_MODE=offline`, which only
  matters once it is back on. The project name to use when re-enabling it is
  `coreopsis` (already set under `wandb:` in `training.yaml`).
- Both SLURM scripts also export `HF_HUB_OFFLINE=1`, so compute nodes never ask
  the Hub for the `meta-llama/Llama-3.2-1B` config the model derives from: it
  must already be in the local HF cache, and since that repo is gated, caching it
  takes an HF token. The scripts source `~/.bashrc`, so an `HF_HOME` exported
  there tells them where that cache is.
- yaml/markdown formatting via prettier (`.prettierrc.toml`; prose wraps at 81
  columns, `proseWrap = "always"`, but yaml at 100), and toml via tombi's VS Code
  extension (`[tool.tombi]` in `pyproject.toml`; `tombi format`, on PyPI, does
  the same in the repo). tombi sorts keys only where a schema asks, and
  `[tool.tombi.schema]` turns schemas off, so keep a table's keys alphabetical by
  hand. Editor defaults live in `.vscode/settings.json`.
