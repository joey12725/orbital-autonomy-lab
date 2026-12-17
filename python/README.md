# The `oal` Python package

[Orbital Autonomy Lab](../README.md) · [Crate contracts](../crates/README.md) · [Policy comparison](../docs/policy-comparison.md) · [Network split](../docs/network-split.md)

Python designs experiments, trains and evaluates policies, and analyses results around the shared Rust engine. The engine is the native module `oal_engine`, built from `crates/oal-py`. This page covers the environment boundary, the conventional RL baselines, the numerical ranker and the training entry points.

> **Mock-environment numbers are not results.** When `oal_engine` is not built, `make_env` warns and falls back to `MockSplitEnv`, a small pure-Python test double of the six-satellite split. It exists to test the contract and to check that learners receive a learning signal. Every run directory produced on it is labeled `"backend": "mock"` with a notice. Do not report, plot or compare its numbers as policy performance.

## Set up

```sh
cd python
uv sync --all-extras                       # numpy, torch (CPU), pytest, ruff, maturin, ...
.venv/bin/maturin develop --release --manifest-path ../crates/oal-py/Cargo.toml   # oal_engine
.venv/bin/pytest                           # the whole Python suite
```

The trainers use the CPU. Cap torch threads with `--threads` (default 2). The tests cap themselves at 2 threads.

## The environment boundary (`oal/env.py`)

| Name | What it is |
|---|---|
| `DecisionBatch` | One row per pending decision with the six `oal.obs/1` arrays (`keys`, `self_job`, `peers`, `history`, `candidates`, `valid`) and an optional `time_us` |
| `BatchEnv` | The Protocol of `oal_engine.BatchEnv`: `reset`, `step`, `done`, `outcomes`, `records_json`, `snapshot`, `restore`, `feature_names`, `schema_digest`, `num_episodes` |
| `make_env(manifest, num_episodes, controlled, workers, backend)` | `backend="auto"` returns the native engine when `oal_engine.BatchEnv` imports, otherwise the mock with a warning. `"native"` and `"mock"` force a choice |
| `env_factory(...)` | A function `num_episodes -> BatchEnv`, the form trainers and evaluation take |
| `collect_episodes(env, act_fn, seeds)` | Runs one episode per slot and returns per-node transitions |
| `AbstainPolicy`, `RandomValidPolicy` | Abstain on every row so the engine applies the manifest's rule, or choose uniformly among valid entries |

### Credit assignment

A transition is one submitted decision of a node, running through that same node's next decision or the end of the episode. It stores the observation arrays, the mask, the proposed and applied actions, the elapsed simulated time, the next observation and `done`. The reward is zero except on the last transition of each participating node, which receives the episode return R, the split delivery share read from `env.outcomes()` after the episode ends. Learning is undiscounted (gamma = 1). No reward appears in any observation. The hand-built trace in `tests/test_env_rollout.py` pins this down.

### Extensions the Python side uses

`crates/README.md` does not yet define these. The mock implements them and the Python side asks the native module to provide them:

| Extension | Used by | Without it |
|---|---|---|
| `DecisionBatch.time_us`, the decision time per row | Elapsed time per transition | Elapsed time is NaN |
| `env.last_applied`, the menu index applied per row of the previous batch | Applied action, the DQN action | Applied is taken to equal proposed |
| `env.observe()`, the current barrier without advancing | Forking after `restore` | The demonstration generator raises |
| `outcomes()["end_time_us"]` | Elapsed time of the last transition | NaN |
| `outcomes()["decision_outcomes"]`, `{(node, seq): (qualifying_receipt, executor_reserve_crossed)}` | Ranker targets | The demonstration generator raises |
| `env.reseed_future(episode, salt)` | Distinct plausible continuations of a fork | All K continuations coincide (the continuation policy must be deterministic); recorded as `k_effective = 1` |

The mock also assumes `keys[:, 0]` and `outcomes()["episode"]` are the slot index `0..num_episodes-1`, and that an abstention (`-1`) is applied as the manifest's rule and counted as a fallback. Columns are otherwise opaque; the one exception is the recurrent encoder, which finds the `history.present` column by name in `feature_names` and refuses to build without it.

### What the mock simulates

Three island nodes (roles D, E, F) after the cut. Cohort jobs start mostly on one holder whose role rotates. Each node has its own true service time, one is slowed by a fault drawn after placement, and links have their own transfer times, an occasional broken link and lost acceptance acknowledgments that can cause duplicate attempts (each loss is keyed by the transfer itself, sender, receiver, job and attempt, so forks share it). Dated capacity advertisements have a period and initial age drawn independently of the sender's load. Energy margins fall with work and transfers; a reserve crossing halves the node's service rate. A return window of limited size opens at a hidden reconnection time; nodes hold only noisy forecasts of it. The menu is run here, offer to either peer, or defer. The outcome is distinct qualifying on-time results divided by cohort size. All ranges in `MockConfig` are illustrative and can be overridden by a `[mock]` table in a TOML manifest.

<a name="conventional-rl"></a>

## Conventional RL (`oal/rl`)

One candidate-scoring network serves every homogeneous node. A context MLP (two 64-unit layers) reads `self_job`, the flattened `peers` and a history encoding. A second MLP scores each menu slot from the context and that slot's candidate features. Invalid slots are masked. A scalar critic head reads the context. Rows never exchange information and no layer normalizes across a batch; a test checks that a row's output does not depend on its batch.

| Algorithm | Trainer, config | Notes |
|---|---|---|
| Independent Double DQN | `DDQNTrainer`, `DDQNConfig` | Masked online argmax, target network, 5-step targets along each node's own chain (a bootstrap observation with no valid slot is skipped, the window extends to the next one with a choice), replay, epsilon-greedy over valid slots |
| IPPO | `IPPOTrainer`, `IPPOConfig` | Local critic, Monte Carlo advantage R - V(o), clip 0.2, advantage normalization per wave, entropy bonus |
| Recurrent IPPO | `RecurrentIPPOTrainer`, `RecurrentIPPOConfig` | Same settings as IPPO (including epochs). A 32-unit GRU over the same 8-event window, from a zero state for every observation; absent history slots leave the state unchanged |

Each module exposes `train(env_factory, config, seed, out_dir=None)` returning metrics and, with `out_dir`, writing `checkpoints/latest.pt`. A checkpoint holds the model, target network, replay buffer, optimizer state, numpy and torch RNG states and the counters, so resuming reproduces the next update bit for bit. `load_policy(path)` returns an `RLPolicy` whose `act(batch)` is the greedy masked argmax.

The default hyperparameters were chosen only so the mock smoke tests pass within their budget. Retune every method on the engine under the same tuning budget before any comparison. `tests/test_rl_losses.py` pins the Double DQN target and the PPO loss terms on hand-set numbers; `tests/test_rl_learning.py` checks that each learner improves on its own initial weights.

## Numerical ranker (`oal/ranker`)

1. **Demonstrations.** `generate_demonstrations(env_factory, seeds, DemoConfig(...))` runs a behaviour policy. At decisions sampled by a keyed draw it snapshots the episode once and forks every valid candidate under K matched continuations: same snapshot, same hidden-future salt k, same fixed continuation policy (abstain to the engine rule by default). The continuation policy must declare `deterministic = True`; a stochastic one is rejected because it would not be matched across candidates. Targets per candidate are the fraction of continuations with a qualifying receipt for the job in hand, the fraction in which the receiving node crossed its reserve, and the mean split share. A rerun produces identical targets. Fork transitions are counted as labeling cost.
2. **Model.** `train_ranker(dataset, RankerConfig(...), seed)` fits three small MLPs on bootstrap resamples of whole decisions, with heads for on-time receipt, resource trouble and share.
3. **Policy.** `RankerPolicy(ensemble, std_max, margin_min, trouble_max)` picks the eligible candidate with the highest mean predicted share. It falls back when nothing is eligible, when members disagree (`std_max`), or when the lead is below `margin_min`. The default fallback abstains so the engine applies its rule. Fallbacks are counted by reason and reported per seed.
4. **Calibration.** `reliability_bins` and `expected_calibration_error` accept hard outcomes or fractions of K continuations. For fractions, `calibration_report(p, y, targets="fraction", continuations=K)` reports `brier` over the individual outcomes (`brier_score_from_fractions`) and the smaller, K-dependent error against the averaged target separately as `brier_vs_soft_target`. With the default `targets="hard"` it refuses non-binary targets.

## The experiment program (`oal/program`)

The analyses of protocol OAL-CPU-01, one module per experiment, run by the shell runners in
[`experiments/program/`](../experiments/program/README.md), which documents their inputs and
outputs: `a_rules` and `a_families` (A), `b_gaps` (B), `c_judgment` (C: the R\*age fit, the
private demonstration set, the rankers, thresholds and analysis over `oal-judgment` rows),
`d_rl` (D), `e_mission` (E), `f_corpus`, `f_audit` and `f_score` (F). Around them: `seeds` (the
seed registry), `freeze` (the one program freeze record and the build identity, the SHA-256 of
`oal`, `oal-mission` and `oal-judgment`), `gates` (the entry gates), `plan` (the run plan) and
`report` (the evidence report). Development measurements outside the protocol are in
`oal/explore` ([headroom map](../docs/headroom-map.md), [placement screen](../docs/placement-screen.md)).

## Training and evaluation

```sh
# RL baselines. --manifest is required for the native engine; the mock reads only [mock].
.venv/bin/python -m oal.train.rl --algo ddqn  --manifest ../scenarios/split24.toml \
    --transitions 150000 --seed 0 --out ../runs/ddqn-s0 --eval-seeds 0:64 --threads 2
.venv/bin/python -m oal.train.rl --algo ippo  ... --out ../runs/ippo-s0
.venv/bin/python -m oal.train.rl --algo rippo ... --out ../runs/rippo-s0
# Continue a run with a larger budget.
.venv/bin/python -m oal.train.rl --algo ddqn ... --transitions 300000 --out ../runs/ddqn-s0 \
    --resume ../runs/ddqn-s0/checkpoints/latest.pt

# Ranker: demonstrations, training, calibration and evaluation in one run.
.venv/bin/python -m oal.train.ranker --manifest ../scenarios/split24.toml --demo-episodes 100000:100200 \
    --k 4 --sample-prob 0.25 --seed 0 --out ../runs/ranker-s0 --eval-seeds 0:64
```

`--backend mock` forces the test double; the manifest path above is an example. Override any config field with `--set field=value`. A run directory holds `config.json` (every input, manifest and schema digests, git commit), `metrics.jsonl` (one line per wave or ranker epoch), `checkpoints/`, `eval.jsonl` (one line per policy and seed) and `summary.json`. Every JSONL row and every printed line carries `backend`, and on the mock the notice as well. A resumed run appends to `metrics.jsonl` and `eval.jsonl`.

Both CLIs evaluate on the same held-out seeds by default (`0:64`, `DEFAULT_EVAL_SEEDS`), so RL, ranker and rule results pair seed by seed. RL training seeds (`derive_seeds`) and ranker demonstration seeds (`demo_seeds`, indexed by `--demo-episodes`) both carry the top bit and never coincide with them. The ranker's demonstration indices start past the program's registered demonstration stream (0 to 99,999), which they never touch. The ranker refuses to run when any demonstration seed, generated or loaded with `--dataset`, is an evaluation seed.

From Python, `oal.train.evaluate.evaluate(policy, env_factory, seeds)` runs any policy (a rule callable, an `RLPolicy`, a `RankerPolicy`) on a fixed seed list and returns one outcome dict per seed, including engine fallbacks and policy-side fallbacks. `paired_differences(a, b)` compares two such lists seed by seed with a bootstrap interval over whole seeds.

### Interaction budget

One environment transition is one decision row submitted to `step`, counted across all nodes. Give every RL method the same `--transitions` budget. It is then the only stopping rule: `--episodes` and `--transitions` are mutually exclusive, because episode length depends on the policy and an episode cap would stop methods at different transition counts. Use `--episodes` only for smoke runs. A trainer stops at the first wave boundary at or after the budget, because the return is only known when an episode ends. `summary.json` reports the stopping rule, the exact count and the overshoot, which is less than one wave and never negative. Training seeds are derived from the run seed with the top bit set, so they never coincide with evaluation seeds below 2^63. The ranker's labeling cost (behaviour and fork transitions) is reported separately in its summary.
