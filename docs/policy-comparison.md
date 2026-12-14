# Which policy belongs on a satellite?

[Network split](network-split.md) · [Environment](environment.md) · [Recovery challenge](lost-receipt.md) · [Orbital Autonomy Lab](../README.md) · [Mission study](mission-study.md)

**Evaluation protocol.** Model comparisons require the integrated engine. No policy scores are available yet.

**How much on-time work does a larger decision model buy when messages go stale, and how much payload work does it displace?** Run this comparison first on the six-satellite split. Reuse the Rust environment for communications, verified fault recovery and navigation with task-specific training and separate rankings.

## Minimum intelligence for the mission

For each contact gap, hardware mix and service target, ask which eligible local policy meets the [unassisted success criterion](lost-receipt.md#score-service-health-and-supervision-together) at the lowest measured cost. Report failures as well as successes. If a rule meets the target, publish the cases where a learned policy buys extra service, reduces intervention or wastes compute.

Use the same parent, numerical settings and workload for each paired comparison. An expensive model must not automatically receive a smaller neighborhood, more accurate forecasts or faster simulated hardware. Test fidelity separately using the [slice checks](environment.md#how-to-cut-a-slice-without-inventing-an-outage). A different policy may create different queues and temperatures after its first action. Keep the observation rules identical as the histories diverge.

## The field

| Group | First comparison | Question |
|---|---|---|
| Controls | Local-only, static allocation, strongest tuned resource-aware scheduler | How much of the problem can simple rules solve? |
| Jev-style student | A compact numerical candidate ranker trained on the same demonstrations as Qwen | Do we need a language model to use the information? |
| Qwen3.5 | **0.8B, 2B, 4B** with supervised LoRA, paired with each untuned checkpoint | What does size contribute, and what does fine-tuning contribute at each size? |
| Conventional RL | **Independent Double DQN**, **independent PPO (IPPO)** and **recurrent IPPO** | How do value learning, policy optimization and memory compare under partial information? |
| Hosted references | **GPT-6 Luna**, **GPT-6.2 Sol**, **GPT-6.3 Astra** | How well do general-purpose models choose actions from the same limited evidence? |

The optional larger Qwen is 9B. The optional fourth RL method is MAPPO, with global state available only to a critic during training. Delete the critic for evaluation. Mark this as privileged training and compare it directly with the same decentralized IPPO actor. It cannot coordinate satellites in operation. See [Double DQN](https://arxiv.org/abs/1509.06461), [IPPO](https://arxiv.org/abs/2011.09533), [recurrent PPO](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_recurrent.html) and [TorchRL's multi-agent PPO comparison](https://docs.pytorch.org/rl/main/tutorials/multiagent_ppo.html).

## Compare decisions one at a time

Keep one simulator and vary which decisions a policy owns. Freeze all other decisions to the same reference rules. Report one learned node among fixed neighbors, an entire learned group and a mixed fleet separately.

| Test | Decision given to each policy | Strong comparison | Outcome |
|---|---|---|---|
| Placement | Execute, transfer, defer or abstain | Earliest feasible delivery accounting for queue, energy, heat and link time | Value delivered on time |
| Communications | Choose next hop, buffer, request status or retry | Contact-aware routing and retry at the last feasible time, adjusted for uncertainty | Return success, tail delay, bytes and duplicate service |
| Recovery | Choose an approved diagnostic or recovery procedure and a verification step | State machine with timed retries, independent telemetry checks and fallback | Verified service, missed faults, unnecessary interventions |
| Navigation | Select a feasible slot correction, hold or request a new estimate | Model-based slot controller with the same uncertain estimate | Continuous time in tolerance, delta-v and contacts lost |
| Coupled test | Balance competing demands on the same node | Best composition of development-set rules | Delivery under resource limits, recovery, operator demand and cost |

**Where language might help.** Provide some missions with a revised procedure, a changed customer deadline or an unfamiliar hardware profile. First give everyone the same machine-readable facts. In a separate study compare (a) a deterministic interpreter over the authoritative structured procedure, (b) an offline language model that compiles a ground procedure into the same validated format and (c) a local model that reads the approved text during the incident. Preserve equivalent semantics, record translation errors and charge compilation separately. Hold out complete procedure families. This tests whether language is useful onboard or better used before the pass. Do not penalize a numerical controller for lacking a text parser in the common comparison.

For a decision with missing information, ask for a bounded choice, evidence IDs and an optional confidence, never an unbounded command string. Score diagnosis, action validity, execution and verified recovery separately. An agent that makes a plausible diagnosis and fails to restore service has not solved the incident.

## Three comparisons that answer different questions

1. **Decision quality in simulation.** All contenders control their own copies of the same seeded episode. Give each decision the same simulated delay. Each hosted call represents one virtual satellite, with a fresh request containing only that satellite's local record. No other node's transcript, tools, shared memory or teacher feedback. Pause the experiment clock for host computation, then apply the common delay. Closed-loop actions change later queues and contacts. This is a hypothetical comparison of decision policies. It makes no claim that hosted weights can run in orbit.
2. **Onboard performance.** Disable external inference. Run the rules, ranker, Qwen and conventional RL with measured decision delays, memory, energy and payload contention. Score the primary mission result here. An over-budget model retains its decision-quality result and is marked ineligible for this budget.
3. **Ground advice.** Pair each hosted model with the same frozen onboard policy. Ground may advise an individual satellite using only telemetry received over a valid link. Account for both directions, queueing, API time and expiration. No shared fleet prompt or global allocation. A disconnected satellite uses its own policy for the whole outage. Compare each hybrid with that identical local policy alone. Credit any improvement to the hybrid.

## Keep the choice fair

At each decision event expose a bounded, ordered menu built only from local information. For one job this might be **run here**, **offer to D**, **offer to F**, **defer** or **abstain**. Every offer needs a real peer acceptance and transfer. The same mask excludes unavailable actions for everyone. Hold packet routing and job ordering fixed. Change only worker choice in the first study.

Use one canonical record with local resources, current job, dated neighbor offers, contact estimates, recent actions and acknowledgments. Serialize the same fields and precision to text or numerical tensors. Give all agents the same bounded history. For the memory comparison, unroll recurrent IPPO over that same history with a separate state per satellite. Test persistent local memory separately. Revalidate the choice when applied. Log invalid, late and fallback decisions separately so a strong fallback cannot hide a weak model.

**Example test of judgment.** F advertises an empty queue, but its message is 90 seconds old. D has a longer queue measured two seconds ago. The satellite can also finish the job locally. Vary the age of F's message independently of its actual load. Check whether extra model capacity or memory helps specifically when stale information is misleading.

## Hardware and policy interactions

Begin on the same members of the [generated fleet](../experiments/fleet/README.md). Compare the simple rule and each learned policy at every storage factor in the [mission study](mission-study.md). Include a low-capacity worker, a busy relay and a returning contact. Report which node pays for each decision and where displaced service appears. The existing battery calculator lacks policy execution, so it cannot rank models.

Keep hardware draw, policy assignment and workload assignment separate. Give each policy only the local characteristics it could observe or was provisioned with. Hold out complete parent seeds and at least one hardware mix. A shared set of weights never implies shared state or fleet-wide command authority.

## Training and measurement

- **Qwen.** Use the same text-only checkpoint family, LoRA recipe, precision, examples, exposure count and validation rules. Start with simulator-checked labels from local planners. On a separate matched training set, have Astra propose actions on the same states and evaluate them in simulation. At 2B, compare planner-only against Astra-assisted labels at equal counts. Keep test states out of teacher data. Score on actual deliveries, never agreement with Astra. See [teacher and data handling](#teacher-and-data-handling).
- **RL.** Train from rewards without demonstrations in the primary comparison. Share weights across homogeneous agents, keep local observations separate and count environment transitions across all nodes. Give each method the same interaction and tuning budget. For placement use the value of distinct qualifying receipts as the episode reward, normalized by offered value. For recovery and navigation use their own declared outcomes. Keep resource and authority limits outside reward weights. Compute it after the episode for training only. No live reward channel. Record simulation, training and labeling costs separately for all families.
- **Hosted models.** Use the Responses API with a common action-ID schema, identical instructions and examples, fixed low effort, no tools and a common output ceiling. Repeat at medium on a prespecified subset. The [OpenAI deployment guide](https://developers.openai.com/api/docs/guides/deployment-checklist) lists both settings across the three models. Record model ID, available revision, run date, timeouts, measured usage and latency. Matching effort names does not equalize computation.
- **Evaluation.** Select checkpoints and tune prompts on development cases. Freeze them before paired tests. Use at least three independent training seeds per learned configuration as a starting point. Repeat hosted calls to estimate variability. Pair on external conditions, recompute internal state and resample whole scenarios, tracking training-seed variability separately. If hosted evaluation is costly, preselect a stratified subset and rerun every contender on that same subset. Publish that comparison separately from the larger local test.

**For the short split, the primary score** is the [split delivery share](network-split.md#how-to-score-it). Report paired percentage-point differences from the strongest rule with 95% intervals, the worst 5% of episodes, p99 decision delay, fallback rate, joules, memory and lost payload service. Show unknown hosted energy as unavailable. Choose the cheapest eligible local policy within a predeclared acceptable loss of the best eligible policy. A provisional margin is two percentage points, assessed using the paired interval. This selection follows the separate test of whether learning improves on rules.

## Teacher and data handling

[GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) is a proposed offline teacher. Query one satellite's local view at a time using a typed action menu and [structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs). Keep examples from Astra, the best local rules and simulator-verified alternatives identifiable. Never give Astra a hidden fault schedule or ask it to coordinate the fleet. Check the applicable [terms for use of outputs](https://openai.com/policies/services-agreement/) before training or distributing any derivative model. The independent rules and simulator labels are a complete alternative data source.

For each decision, save episode and node ID, observation time and age, local state, fresh and stale messages, feasible actions, selected ID, decision delay, applied action, fallback reason, subsequent events and validated outcome. Keep the privileged scoring log separate. On development seeds, fork identical futures to compare plausible actions. Use outcomes to rank actions across multiple plausible continuations. Do not turn hindsight about one outage into an input. No rationale text is needed.

For Qwen, start with BF16 LoRA using Unsloth, then retest after quantization. Collect additional student errors only on training seeds. Borrow [Jev's decision pattern](https://openrouter.ai/typesafe/jev-1.14/) for the numerical ranker. Estimate on-time receipt and resource trouble per candidate, check calibration by confidence bin and Brier score, and fall back locally when uncertain. Keep hosted services out of the operational policy.

**Optional reinforcement fine-tuning.** Start from a supervised checkpoint chosen on development seeds. Compare extra supervised learning and GRPO from the same checkpoint at matched data collection cost. [Unsloth's multi-turn guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/training-ai-agents-with-rl) and [TRL's environment support](https://huggingface.co/docs/trl/main/en/openenv) are candidates for Python integration. Validate the adapter on one learner with fixed neighbors. A GRPO result is separate from the conventional RL baselines.

## Autonomy budget

As an initial engineering target, cap policy accelerator time at **0.1% of available equivalent accelerator-seconds per node** over an orbit. Independently test **0.01% average marginal power** relative to the selected payload design. These are proposed budgets. A hosted GPU's wall-clock response time cannot establish flight power consumption.

Measure warm and cold p99 latency, peak resident memory, busy time including retries, incremental joules per decision, fallback frequency and lost useful work under concurrent payload load. Charge encoding, message handling and model residency. On a single shared accelerator, 10 ms of exclusive work every 10 s consumes 0.1% of its time. Run the model when a job, link or resource state changes. Keep continuous control and message validation deterministic.

Report **useful deliveries versus autonomy cost**. Also report deadlines missed while an onboard processor was unavailable. If a rule or small ranker wins, identify the decision regimes where extra inference did or did not pay for itself.

## Pilot budget

The examples below are planning figures from 14 December 2026. Confirm current rates before any hosted evaluation. Follow the [local-first compute plan](scale-and-validation.md#one-month-compute-budget) for training. Record paid API experiments separately from GPU rental.

[Unsloth's Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune) gives approximate BF16 LoRA training footprints of 3, 5, 10 and 22 GB for 0.8B, 2B, 4B and 9B. Measure actual peaks at the chosen sequence length and batch size. These figures describe training, not onboard inference.

| Hosted model ID | Standard input / output per million tokens | Example cost per 1,000 decisions |
|---|---:|---:|
| [gpt-6-luna](https://developers.openai.com/api/docs/models/gpt-6-luna) | $0.10 / $0.50 | $0.18 |
| [gpt-6.2-sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) | $2 / $10 | $3.60 |
| [gpt-6.3-astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | $8 / $40 | $14.40 |

Illustration using 800 uncached input and 200 total billed output tokens per decision, including [reasoning tokens](https://developers.openai.com/api/docs/guides/reasoning). Excludes retries, cache writes, service premiums and discounts. A decision means one satellite choosing once. Estimate the number of calls from a pilot before scaling.
