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
| `lambda/freeze.py` | Writes and verifies the frozen manifest: git revision, lockfiles, config, dataset and split hashes, job code hash. |
| `lambda/budget.py` | Largest billable minutes inside both limits, and the launch plan with deadlines. Refuses when an input or control is missing. |
| `lambda/watchdog.py` | Independent termination timer. Runs on the operator's machine and terminates by instance name, and by instance id once `launch.sh` knows it, at a wall-clock deadline. |
| `lambda/preflight.py` | Fail-closed checklist. Writes the controls and the budget plan. |
| `lambda/launch.sh` | Local orchestration from manifest check to confirmed termination. |
| `lambda/run_job.sh`, `lambda/setup_instance.sh`, `lambda/check_env.py` | On the instance: verify, build the pinned environment and check it against the pins, train, evaluate, mark done. |
| `lambda/lambda_api.py`, `lambda/mock_lambda.py` | Minimal API client and command line; local mock used by tests and the rehearsal. |

Training and evaluation code is in [`python/oal/qwen`](../python/oal/qwen).

## Freeze before renting

Do all of this at a desk, with no instance running. Each step fails loudly if something is missing.

1. **Build the dataset from engine records.** Demonstrations are JSONL rows `{"schema":1,"parent","episode","decision","local","target","teacher","weight"}` with an optional `family`. Menu ids must equal their index, as in the engine contract, so a reply is applied as the menu index it names. The language-model policy always picks an entry: rows teaching abstention (target `-1`) are rejected with their own reason. Splits are by parent seed (70/15/15 by hash), never by row. Oversized rows are rejected, not truncated, against a UTF-8 byte bound that cannot be exceeded by a byte-level tokenizer.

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
       --data jobs/lambda/frozen/data --out jobs/lambda/frozen/qwen3.5-4b.json
   python3 jobs/lambda/freeze.py verify --manifest jobs/lambda/frozen/qwen3.5-4b.json
   ```

   `freeze.py write` refuses a dirty tree or an unpinned config. After freezing, change nothing tracked by git. Any change requires a new commit and a new manifest.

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

`python -m oal.qwen.dryrun` builds a tiny tokenizer and a tiny randomly initialized Qwen3-style model locally and runs the same dataset, collator, LoRA, loss and optimizer code as the GPU job. Twenty uninterrupted updates and ten updates, a checkpoint, a fresh-process resume and ten more give identical sampled example IDs, bit-identical losses, identical adapter and optimizer tensors, and identical decoded choices. On this desktop it takes about 22 seconds on two threads (measured). It proves pipeline correctness only. It says nothing about how well any Qwen checkpoint chooses actions; decision quality is scored on deliveries in the engine.

`tests/test_qwen_launch_rehearsal.py` runs `launch.sh --rehearsal`: the same sequence against the local mock API, with a directory standing in for the instance and the CPU environment. It checks that the watchdog was armed before the launch request, that the plan stays inside both limits, that artifacts were exported, that termination was confirmed and that the run was recorded in the ledger. Its failure cases: a launch request that times out or fails while the instance is created later (terminate-confirm catches it, or the watchdog stays armed and terminates it), a hangup or termination signal to the launching terminal mid-run, and a non-loopback API base in a rehearsal. `tests/test_qwen_watchdog.py` covers empty or malformed listings, a target whose name never matches, and an instance that appears late. The rehearsal never contacts a non-loopback API.

Not established here: CUDA behaviour, bf16 numerics, peak GPU memory, Unsloth, the real API's responses and billing, and whether `AutoModelForCausalLM` loads the chosen Qwen3.5 checkpoint. The first minutes of the first rental measure these; the early export makes them visible before most of the budget is spent.

## Go/no-go checklist

This is the CPU go/no-go gate of protocol OAL-CPU-01 ([preregistration, "CPU go/no-go gate"](../docs/preregistration.md#cpu-gono-go-gate)), item by item. The training corpus is Experiment F's frozen fork-v1 corpus, built in one command by `experiments/program/run_f.sh production`. That command generates the corpus, audits it, freezes it, verifies the freeze and runs the exact-resume dry run on the corpus rows. **Current verdict: no-go.** The open items below block a rental.

Status words: **verified on CPU** means checked on this desktop on the development corpus (`run_f.sh development`, integration seeds 1000-1999, 144 rows) or by the test suite. **Open** means not yet established. **No-go** means it is known to fail now.

**Dataset and model**

| Item | Status |
|---|---|
| Required row and parent quotas met | **No-go.** Strata A1, A2 and A3 fill their development quotas. The judgment stratum (needs Experiment C's controlled scenario and R*_age) and the hardware holdout family do not exist yet, so `freeze.json` records a shortfall. No production corpus has been generated. |
| No leakage | Verified on CPU on the development corpus. Nine of the ten section 7 checks pass (`audit/leakage.json`). Check 8 (freshness-redacted view) is not applicable until the judgment stratum exists. |
| No unsupported labels | Verified on CPU. Every row's fork-v1 label is recomputed from its stored outcomes (`validate_fork`). Rows where every candidate violates a hard constraint go to the ledger. Caution, measured on the development corpus: 83% of labels are decided only by the lowest-index tie-break. The label is then `run_local` whenever that action is offered. Review this before training on the corpus. |
| No unverified continuation behaviour | Verified on CPU (`tests/test_f_g4.py`). Abstention applies the manifest fallback (`defer`) natively. The continuation is therefore R* (`edf_pull`), supplied as explicit menu indices, which reproduces the engine's rule-only digest. |
| Independent regeneration passes | Verified on CPU. A keyed 1% parent sample reproduces records, targets and labels byte for byte. Re-observing whole barriers under three salts gives identical rows. |
| Model repository and 40-character revision pinned | **No-go.** `model.id` and `model.revision` are `TODO-PIN`. |
| Checkpoint access and licence | Open. |
| Real tokenizer: chat template, single end-of-turn token, menu outputs | Open. This needs the pinned tokenizer, which means a download. |
| All accepted records fit tokenizer and template | Partly verified. Every accepted row is at most 3,008 UTF-8 bytes (3,072 minus 64). The measured maximum is 2,315 bytes on a 1,152-row pilot. A byte-level tokenizer cannot exceed the byte count. Checking against the real tokenizer is open. |
| LoRA target modules present | Verified on the tiny Qwen3-architecture model only. Open for the pinned checkpoint. |
| Locked GPU dependencies match the source lockfile | Not re-checked in Experiment F. `freeze.py` and `check_env.py` enforce it at freeze and on the instance. |

**Pipeline**

| Item | Status |
|---|---|
| Tiny-model CPU dry run passes | Verified on CPU, on synthetic rows (`oal.qwen.dryrun`) and on corpus rows (`oal.qwen.dryrun --data runs/program/f/development/assembly-a/qwen`). |
| 20 updates equal 10 + fresh process + 10: examples, losses, adapter, optimizer, decoded actions | Verified on CPU, on the development corpus rows. |
| Collator, response-only loss mask and evaluation parsing tests | Verified on CPU (`tests/test_qwen_train.py`, `tests/test_qwen_render.py`, `tests/test_qwen_dataset.py`). |
| Production dataset paths consumed by the training and evaluation loaders | Verified on CPU for the corpus layout (`assembly-a/qwen/{train,dev,test}.jsonl` and `report.json`). The production corpus itself is open. |
| Clean-tree production freeze and verification for each size | Open. `run_f.sh production` refuses a dirty tree. `freeze.py write` then freezes per size. |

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
