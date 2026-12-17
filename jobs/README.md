# Rented GPU jobs

[Orbital Autonomy Lab](../README.md) · [Policy comparison](../docs/policy-comparison.md) · [Compute budget](../docs/scale-and-validation.md#one-month-compute-budget)

**Status.** The Qwen3.5 LoRA pipeline and this launch kit pass their CPU checks: exact resume on a tiny local model, and a full launch rehearsal against a local imitation of the Lambda API. No GPU run, real API call, model download or rental has happened. The Unsloth code path has not been executed.

One rental trains one frozen configuration on one GPU within the month's limits: **$20 of compute and $25 in total including tax and every fee**. A rental needs a tested independent termination timer, early artifact export, termination confirmation and no persistent volume. The kit refuses to launch without them.

## What is here

| Path | Purpose |
|---|---|
| `lambda/configs/qwen3.5-{0.8b,2b,4b}.json` | Frozen training configurations. Model repository and revision are `TODO-PIN` until verified at rental time. |
| `lambda/rental.example.json` | Template for `lambda/rental.json`, the values read at rental time (ignored by git). |
| `lambda/requirements-gpu.txt` | Hashed Python pins for the GPU job, exported offline from `python/uv.lock`, torch excluded. |
| `lambda/freeze.py` | Writes and verifies the frozen manifest: git revision, lockfiles, config, dataset and split hashes, Experiment F's freeze record for the dataset, job code hash. A real manifest needs an F freeze that is production, full tier, frozen, with every rental condition true and matching hashes. |
| `lambda/budget.py` | Largest billable minutes inside both limits, and the launch plan with deadlines. Refuses when an input or control is missing. |
| `lambda/watchdog.py` | Independent termination timer. Runs on the operator's machine and terminates by instance name, and by instance id once `launch.sh` knows it, at a wall-clock deadline. |
| `lambda/preflight.py` | Fail-closed checklist. Writes the controls and the budget plan. |
| `lambda/launch.sh` | Local orchestration from manifest check to confirmed termination. |
| `lambda/run_job.sh`, `lambda/setup_instance.sh`, `lambda/check_env.py` | On the instance: verify, build the pinned environment and check it against the pins, train, evaluate, mark done. |
| `lambda/lambda_api.py`, `lambda/mock_lambda.py` | Minimal API client and command line; local mock used by tests and the rehearsal. |

Training and evaluation code is in [`python/oal/qwen`](../python/oal/qwen).

## Freeze before renting

Do all of this at a desk, with no instance running. Each step fails loudly if something is missing.

1. **Build the dataset from engine records.** A real launch trains only on Experiment F's frozen production corpus: `experiments/program/run_f.sh eval` writes it to `runs/program/f/eval/`, and its rental bundle is `runs/program/f/eval/exports/qwen`, which holds the train and dev splits only (see [Go/no-go checklist](#gono-go-checklist)). `freeze.py write` without `--rehearsal` refuses any dataset whose F freeze record (`runs/program/f/eval/freeze.json`, or `--f-freeze PATH`) is missing, or fails any of these: schema `oal.f.freeze/3`; production, full tier and frozen from a clean tree; all ten leakage checks, integrity and quotas passed; a sealed commitment; every rental condition true; the corpus gates passed; and the bundle's dataset, split and file hashes equal to the dataset's. `freeze.py`, preflight and `launch.sh` refuse any dataset directory holding a test or holdout file, even for a rehearsal (ruling A of `docs/amendments-before-freeze.md`). A development corpus, or a dataset built directly as below, can only be rehearsed. Demonstrations are JSONL rows `{"schema":1,"parent","episode","decision","local","target","teacher","weight"}` with an optional `family`. Menu ids must equal their index, as in the engine contract, so a reply is applied as the menu index it names. The language-model policy always picks an entry: rows teaching abstention (target `-1`) are rejected with their own reason. Splits are by parent seed (70/15/15 by hash), never by row. Oversized rows are rejected, not truncated, against a UTF-8 byte bound that cannot be exceeded by a byte-level tokenizer.

   ```sh
   cd python
   .venv/bin/python -m oal.qwen.dataset demos.jsonl ../jobs/lambda/frozen/data \
       --max-length 3072 --template-overhead 64 --holdout '{"mix-b": ["hw-mix-b"]}'
   ```

   Read `frozen/data/report.json` (rows per split, class balance by action type, menu sizes, length buckets) and `rejections.jsonl`. Rows taught by `astra` on test or held-out parents are rejected.

2. **Pin the model.** In the chosen config, replace `model.id` with the verified Hugging Face repository of the text-only Qwen3.5 checkpoint and `model.revision` with the 40-character commit hash shown on its history page. Do not use a branch name. Check that the license permits the use and that the repository is not gated. `freeze.py` and the preflight apply the trainer's own config validation, so a branch or tag name, or any other config error, is refused at the desk rather than on a billed instance.

3. **Regenerate the GPU pins if `python/uv.lock` changed.** The command is in the header of `lambda/requirements-gpu.txt`.

4. **Pass the CPU gate and the suite.**

   ```sh
   cd python
   .venv/bin/python -m oal.qwen.dryrun          # prints PASS: pipeline correctness only
   .venv/bin/pytest tests/test_qwen*.py         # includes the launch rehearsal
   ```

5. **Commit, then freeze from a clean tree.**

   ```sh
   python3 jobs/lambda/freeze.py write --config jobs/lambda/configs/qwen3.5-4b.json \
       --data runs/program/f/eval/exports/qwen --out jobs/lambda/frozen/qwen3.5-4b.json
   python3 jobs/lambda/freeze.py verify --manifest jobs/lambda/frozen/qwen3.5-4b.json
   ```

   `freeze.py write` refuses a dirty tree, an unpinned config or a corpus whose F freeze does not allow a rental. `freeze.py verify`, the preflight and `launch.sh` re-read the F freeze record and refuse if it no longer allows a rental or differs from the one the manifest hashed (on the instance, where the record is not shipped, the manifest's summary of it is checked). The F record's own `rental.decision` stays `no-go` until the GPU host clears its `unverified` items; the manifest records it. After freezing, change nothing tracked by git. Any change requires a new commit and a new manifest.

## Runbook: from "requote the rate" to "termination confirmed"

Run everything from the repository root on an always-on Linux machine with `ssh`, `rsync`, `git`, `setsid` and Python 3.12 or newer. The watchdog runs on this machine. If it sleeps, loses power or loses network, nothing terminates the instance. See [backstop](#backstop).

1. **Requote the rate.** Read the current hourly price of the instance type, either from Lambda's instances page or with the API (`export LAMBDA_API_KEY` first, see step 3):

   ```sh
   python3 jobs/lambda/lambda_api.py quote --instance-type gpu_1x_a6000
   python3 jobs/lambda/lambda_api.py list       # must print [] (no stray instances)
   ```

   Confirm the region has capacity. Rates in the docs are planning figures from 14 December 2026.

2. **Fill `jobs/lambda/rental.json`.** Copy `rental.example.json` and replace every `TODO-PIN`:
   - `quote.rate_usd_per_hour` and `quote.quoted_at_utc` from step 1. The quote expires after 60 minutes.
   - `tax_rate` as a fraction, `0` only if no tax applies.
   - `prior_spend.compute_usd` (pre-tax compute already billed this month) and `prior_spend.all_in_usd` (everything billed this month, including tax and fees), from the billing page.
   - `prior_spend.includes_runs`: the names of this month's earlier runs whose charges those figures already include. Every run `launch.sh` starts is recorded in `<export_dir>/ledger.jsonl`; the preflight adds each run of this calendar month (UTC) not listed here at its recorded cost (the planned maximum until the run has a confirmed finish). Keep `export_dir` the same all month.
   - `region`, `ssh_key_name` (registered with Lambda), `ssh_private_key_path`.
   - `torch.version` and `torch.index_url`: a CUDA build of the torch version in `python/uv.lock` that supports the instance's driver. Confirm the wheel exists on that index.
   - `seed_indices`: which entries of the config's frozen `train.seeds` this rental trains, in order.
   - `reserves_minutes`: startup (boot, environment, model download), export (final pull) and teardown (termination latency and the last billed minute). Keep at least 2 teardown minutes.

3. **Export the API key in this shell only.** Never put it in a file, an argument or the instance.

   ```sh
   read -rs LAMBDA_API_KEY && export LAMBDA_API_KEY
   ```

   A key created for this rental and deleted afterwards limits exposure.

4. **Run the preflight on its own.** Every item must pass.

   ```sh
   python3 jobs/lambda/preflight.py --rental jobs/lambda/rental.json \
       --manifest jobs/lambda/frozen/qwen3.5-4b.json --run-dir /tmp/oal-preflight --online
   ```

   Read the budget line: billable minutes, the binding limit, training minutes, and the projected month totals against $20 and $25. If the training minutes are too few for the configured updates, stop here. A run that stops at the deadline still exports a resumable checkpoint.

5. **Launch.** Keep the machine awake for the whole run:

   ```sh
   systemd-inhibit --what=sleep:idle --why="Lambda job" \
       bash jobs/lambda/launch.sh jobs/lambda/rental.json jobs/lambda/frozen/qwen3.5-4b.json
   ```

   `launch.sh` verifies the manifest, reruns the preflight (including the watchdog self-test against the mock API and the online quote check), takes the launch time, **arms the watchdog by instance name before the launch request**, launches one instance with no file system, waits for it, ships the committed tree (`git archive`) with the frozen data and manifest, and starts `run_job.sh`. On the instance, `run_job.sh` verifies every hash again, builds the pinned environment, checks CUDA, trains each seed with the plan's training deadline, evaluates on dev (each adapter and the untuned base), and writes `out/JOB_DONE`.

6. **Watch the early export.** The first pull is one minute after the job starts, then every `export_every_seconds`. Artifacts land in `jobs/lambda/runs/<run>/export/`:
   - `env/` (driver, `pip freeze`, torch and CUDA versions) and `seed-*/run.json` (LoRA targets found in the checkpoint, real token lengths).
   - `seed-*/train_log.jsonl`: one line per update with loss, sampled example IDs, and measured seconds, tokens and peak memory. Use the first updates to compute training tokens per dollar. If throughput or memory is unacceptable, stop the run (step 8 command) rather than let it spend.
   - `seed-*/ckpt-*`: adapter, optimizer, scheduler, RNG states, sampler plan and cursor, tokenizer, manifest of hashes. The first checkpoint is at update 10.

   `jobs/lambda/runs/<run>/watchdog/watchdog.json` shows the watchdog's phase and heartbeat.

7. **Let it finish.** When `JOB_DONE` appears, or half the export reserve after the training deadline, `launch.sh` makes a final pull, terminates the instance through the API and polls until the API reports it gone (two consecutive observations, each instance re-read by id). The watchdog sees the instance gone and exits. If `launch.sh` dies, the watchdog still terminates at the deadline. If the launch request itself failed, `launch.sh` looks for an instance under the run name for five minutes; if none appears it prints `NO INSTANCE OBSERVED` and leaves the watchdog armed until its deadline, because the provider may still create one.

8. **Confirm termination.** `launch.sh` prints `termination confirmed` and writes `summary.json` with `"termination_confirmed": true`. Then check independently:

   ```sh
   python3 jobs/lambda/lambda_api.py list       # must print []
   ```

   and the Lambda dashboard. To stop a run early at any point:

   ```sh
   python3 jobs/lambda/lambda_api.py terminate-confirm --name <run name>
   ```

9. **Record the spend.** Add the invoiced charge to the month's prior spend before any further rental, and add the run name to `prior_spend.includes_runs`. Until then the preflight counts the run at its ledger estimate. `summary.json` and the ledger hold only local-clock estimates. Delete the rental's API key.

### Backstop

The watchdog is a single process on one machine. To cover a loss of that machine, arm a second copy on another always-on host with the same key, the run name printed by `launch.sh` and a deadline a few minutes after the first:

```sh
LAMBDA_API_KEY=... python3 jobs/lambda/watchdog.py arm --instance-name <run name> \
    --deadline-unix <watchdog fire time + 300> --state-dir /tmp/oal-watchdog-2
```

A watchdog armed by name before the instance exists waits for the deadline, terminates whatever carries that name, and exits once the API confirms it is gone. If it never sees an instance with that name, it writes `ALERT` and exits unconfirmed rather than reporting success.

### If something goes wrong

| Symptom | Action |
|---|---|
| Preflight item fails | Do not rent. Fix the input; rerun. |
| `watchdog/ALERT` exists, or `launch.sh` prints `TERMINATION NOT CONFIRMED` | Terminate in the dashboard now, then `lambda_api.py list`. |
| `launch.sh` prints `NO INSTANCE OBSERVED` (the launch request failed) | Do not stop the watchdog. Check the dashboard and `lambda_api.py list` now and again a few minutes later; terminate anything carrying the run name. |
| Terminal closed, `^C` or logout while `launch.sh` runs | `launch.sh` still makes the final pull, terminates, confirms and writes `summary.json` (read `launch.log` in the run directory). The watchdog keeps running in its own session. |
| `launch.sh` killed with SIGKILL, or the machine lost | Nothing tears down but the watchdog. Run `terminate-confirm --name <run>` now rather than wait. |
| Job stopped at the deadline | The exported checkpoint resumes with `--resume auto` on the same frozen manifest in a later rental, from the saved optimizer, scheduler, RNG and sampler state. Bit-exact resume is established on CPU only; on CUDA (bf16, `determinism.cuda: "warn"`) it may drift. The preflight refuses a resume whose `env/torch.json` shows a different torch version from the rental's. |
| `train_lora` reports LoRA targets missing, `end_of_turn` not a single token, or `logits_to_keep` ignored | The checkpoint differs from the configuration's assumptions. Stop, fix the config on the desk, refreeze. |

## What the CPU checks establish

`python -m oal.qwen.dryrun` builds a tiny tokenizer and a tiny randomly initialized Qwen3-style model locally and runs the same dataset, collator, LoRA, loss and optimizer code as the GPU job. Twenty uninterrupted updates and ten updates, a checkpoint, a fresh-process resume and ten more give identical sampled example IDs, bit-identical losses, identical adapter and optimizer tensors, and identical decoded choices. On the development machine it takes about 22 seconds on two threads (measured). It proves pipeline correctness only. It says nothing about how well any Qwen checkpoint chooses actions; decision quality is scored on deliveries in the engine.

`tests/test_qwen_launch_rehearsal.py` runs `launch.sh --rehearsal`: the same sequence against the local mock API, with a directory standing in for the instance and the CPU environment. It checks that the watchdog was armed before the launch request, that the plan stays inside both limits, that artifacts were exported, that termination was confirmed and that the run was recorded in the ledger. Its failure cases: a launch request that times out or fails while the instance is created later (terminate-confirm catches it, or the watchdog stays armed and terminates it), a hangup or termination signal to the launching terminal mid-run, and a non-loopback API base in a rehearsal. `tests/test_qwen_watchdog.py` covers empty or malformed listings, a target whose name never matches, and an instance that appears late. The rehearsal never contacts a non-loopback API.

Not established here: CUDA behaviour, bf16 numerics, peak GPU memory, Unsloth, the real API's responses and billing, and whether `AutoModelForCausalLM` loads the chosen Qwen3.5 checkpoint. The first minutes of the first rental measure these; the early export makes them visible before most of the budget is spent.

## Go/no-go checklist

This is the CPU go/no-go gate of protocol OAL-CPU-01 ([preregistration, "CPU go/no-go gate"](../docs/preregistration.md#cpu-gono-go-gate)), item by item, as amended by the Experiment F ruling ([docs/amendments-experiment-f.md](../docs/amendments-experiment-f.md)). The training corpus is Experiment F's frozen fork-v1/2 corpus, built in one command from a clean tree by `experiments/program/run_f.sh eval --workers 8` (full tier, 5,632 rows; `--tier half` or `--tier quarter` select the smaller tiers, recorded in the freeze). That command generates the corpus, audits it, freezes it, verifies the freeze and runs the exact-resume dry run on the corpus rows. Outputs go to `runs/program/f/eval/`. **Current verdict: no-go.** The open items below block a rental.

The freeze machine-checks the ruling's rental conditions and writes them to `freeze.json` under `rental` (`python -m oal.program.f_corpus verify RUN` recomputes every hash of the freeze and prints the decision; it exits 0 only when everything verifies, 3 when something differs and 2 when it cannot start). The launch kit enforces them: `jobs/lambda/freeze.py`, the preflight and `launch.sh` refuse a real launch on any corpus whose F freeze is not production, full tier and frozen with every condition true and matching hashes; a development corpus can only be rehearsed. The corpus gates are: tier `full` with 5,632 accepted rows and 768 test rows; at most 5% of labels decided by the lowest-index tie-break; no action type above 70% of labels; at least 150 decisive and 75 rule-out test rows. The freeze also requires all ten leakage checks, the 1% regeneration, the stochastic probe and identical double assembly to pass. Any item it cannot check on the CPU (listed under `rental.unverified`) keeps the decision at no-go until the GPU host checks it. A pass permits consideration for imitation research only, never delivery evidence on this distribution (ruling 5).

The four-baseline table (majority type, always `run_local`, the rule's choice r, exact uniform expectation) is computed from the frozen corpus by `python -m oal.program.f_score baselines DIR`. Its hash is sealed in the freeze. A production table is shown only with `--unseal`, which is logged. Model answers are scored later by `python -m oal.program.f_score score DIR ANSWERS --model NAME --seeds S1,S2,S3` (the configuration's training seeds as the answers file records them). Its table includes every baseline, so on a production corpus it too needs `--unseal` and is logged. A (test row, seed) answer absent from the file is a missing primary prediction and withholds the verdict.

Status words: **verified on CPU** means checked on the development machine on the development corpus (`run_f.sh dev --tier pilot`, integration seeds 1000-1999, 1,152 ordinary rows plus the hardware holdout stratum) or by the test suite. **Open** means not yet established. **No-go** means it is known to fail now. **Passed on the production corpus** means the registered run of 17 December 2026 checked it on Experiment F's frozen corpus; only pass or fail is published ([results](../docs/results.md)).

**Dataset and model**

| Item | Status |
|---|---|
| Required row and parent quotas met; rental corpus gates pass | **Passed on the production corpus**: the full quotas (3,584 training, 768 development, 768 test and 512 hardware holdout decisions) and every corpus gate. The judgment stratum is built from Experiment C's family (`scenarios/families/prereg-c-judgment.toml`) and its frozen `rstar_age.json`. |
| No leakage | **Passed on the production corpus**: all ten checks pass. Check 3 is exact and structural: a record allowlist, an identifier search and a perturbation of non-input fields. |
| No unsupported labels | Verified on CPU. Every row's fork-v1/2 label (tie-break: rule, then input bytes, then index) is recomputed from its stored outcomes, the stored rule choice r and the stored optimal set O (`validate_fork`). Rows where every candidate violates a hard constraint go to the ledger. The index-decided share is a rental gate. |
| No unverified continuation behaviour | Verified on CPU (`tests/test_f_g4.py`). The continuation is R* from `frozen/rstar.json`, supplied as explicit menu indices. Salt 0 is the identity; the teacher uses salts 1-4. |
| Independent regeneration passes | **Passed on the production corpus**, and verified on CPU on the development corpus. A keyed 1% parent sample is regenerated on a reference path that shares none of the generator's fast paths (the binaries' text manifests, one restored slot per continuation, Python stepping with the rule's choices, outcomes read in Python) and reproduces records, targets, weights, labels, every continuation's outcomes and digests and the applied actions byte for byte. A wrong fast path in the generator is caught (`test_the_regeneration_catches_a_wrong_generator_fast_path`). Selected barriers are re-observed under swap salts 0, 7, 99 and 1 and give identical prompts. |
| Model repository and 40-character revision pinned | **No-go.** `model.id` and `model.revision` are `TODO-PIN`. |
| Checkpoint access and licence | Open. |
| Real tokenizer: chat template, single end-of-turn token, menu outputs | Open. This needs the pinned tokenizer, which means a download. |
| All accepted records fit tokenizer and template | Partly verified. Every accepted row's prompt plus its longest valid response is at most 3,008 UTF-8 bytes (3,072 tokens minus a 64-token template reserve). This assumes at least one byte per token, which holds for byte-level BPE. At the desk, with the pinned tokenizer files and no GPU, `python -m oal.qwen.token_fit --config CONFIG --data runs/program/f/eval/assembly-a/qwen --out token_fit.json` checks every prompt of every split with every valid response against the pinned tokenizer. Test and holdout rows never ship to the GPU host (ruling A); the bundle there is `exports/qwen`. It must pass before training. |
| LoRA target modules present | Verified on the tiny Qwen3-architecture model only. Open for the pinned checkpoint. |
| Locked GPU dependencies match the source lockfile | Not re-checked in Experiment F. `freeze.py` and `check_env.py` enforce it at freeze and on the instance. |

**Pipeline**

| Item | Status |
|---|---|
| Tiny-model CPU dry run passes | Verified on CPU, on synthetic rows (`oal.qwen.dryrun`) and on corpus rows (`oal.qwen.dryrun --data runs/program/f/dev/exports/qwen`). |
| 20 updates equal 10 + fresh process + 10, with loss weights: examples, losses, adapter, optimizer, decoded actions | Verified on CPU, on the development corpus rows. Decisive training rows carry loss weight 3.0 and all others 1.0; the trainer normalises by summed response-token weight. |
| Collator, response-only loss mask and evaluation parsing tests | Verified on CPU (`tests/test_qwen_train.py`, `tests/test_qwen_render.py`, `tests/test_qwen_dataset.py`). |
| Production dataset paths consumed by the training and evaluation loaders | Verified on CPU for the bundle layout (`exports/qwen/{train,dev}.jsonl` and `report.json`). Test rows are scored at the desk after the model lock (`f_score score --unseal`). The production corpus exists and passed the exact-resume dry run on CPU; no GPU loader has read it. |
| Clean-tree production freeze and verification for each size | Open. `run_f.sh eval` refuses a dirty tree. `freeze.py write` then freezes per size. |

**Rental controls**

| Item | Status |
|---|---|
| Mock launch rehearsal, including failure recovery, watchdog armed before launch, early export and confirmed termination | Verified on CPU (`tests/test_qwen_launch_rehearsal.py`). The preflight requires 5 GiB free at the export target. |
| Prior spend and maximum new spend reconciled | Verified against the mock (`tests/test_qwen_freeze.py`). The real ledger is open. |
| Fresh at-launch quote inside $20 compute and $25 all-in | Open until rental time. |
| Startup, export, evaluation and teardown in reserved minutes | Verified in the budget plan on the mock. |
| Watchdog host stays awake and connected | Open until rental time. |
| No persistent volume | Enforced by the kit and verified in the rehearsal. |

CUDA behaviour, bf16 numerics, peak GPU memory, Unsloth and the real API stay open by construction (see "What the CPU checks establish").
