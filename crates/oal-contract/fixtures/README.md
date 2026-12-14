# Contract fixtures

Machine-readable fixtures for consumers of the policy contract outside Rust. Tests keep every file here current: `oal-contract/tests/fixtures.rs` checks the layout and every derived file against the codecs, and `oal-conformance/tests/contract_fixtures.rs` checks the records against the engine. To rewrite them after a deliberate change, run both tests with `OAL_BLESS=1`.

| File | What it is |
|---|---|
| `layout.json` | The tensor layout `oal.obs/2` as built: schema name, schema digest, value range, and for each block its name, dtype, shape without the batch axis and ordered columns, each with a one-line meaning and its scale. |
| `records/NAME.json` | One `LocalRecord` the engine showed a node, exactly as `to_json` writes it (one line). |
| `records/NAME.txt` | Its `to_text` rendering. |
| `records/NAME.tensors.json` | Its tensors: an object with `self_job` (list), `peers`, `history` and `candidates` (lists of rows) and `valid`. Each value is the `f32` written in its shortest form that reads back to the same `f32`. |

## The records

| Name | What it pins |
|---|---|
| `split24_first_offer` | The 24-job split under greedy pull: E's first decision with offers on its menu. |
| `job42_minute25` | Job 42, receipt lost, retry-immediately rule: E's second decision at minute 25, raised by F's advert. E is in limited mode with its worker stopped, so its own `service` and `backlog` are unbounded and `run_local` is not offered. |
| `paused_self` | E throttled to zero in nominal mode: `run_local` is on the menu with no `finish`, `staged` or `slack`. |
| `paused_peer` | E's neighbour in safe mode advertises unbounded `service` and `backlog`: the offer to it has no estimate. |
| `no_route` | No ground contact is known to E or its neighbour: every `staged` and `slack` is absent. |
| `bounds` | Four peers in the record (a fifth is logged as overflow), two forecasts, eight history events, an attempt with no receipt, and the fullest menu the rules build: run here, three duplicate offers, a query and defer. |

## Field names a consumer must use

Read the JSON keys exactly as `to_json` emits them. `crates/README.md` ("The record in each codec") lists every field by its JSON path, with how the text and tensors carry it.

- The decision time is `now`; the response deadline is `due`. There is no `now_us`: every time and duration is an integer count of microseconds, without a unit suffix in the key.
- The menu is `candidates`, a list of objects `{"id", "action", "estimate"}`. There is no `menu`. `id` equals the entry's index and is what a choice names.
- `action` is externally tagged: `"run_local"`, `"defer"`, `{"offer": {"peer": 0, "duplicate": false}}`, `{"query": {"peer": 0}}` or `{"procedure": 3}`.
- `estimate` is `{"finish", "staged", "slack", "info_age", "energy_uj", "displaces_local"}`; the first four may be `null`, meaning no estimate. `slack: null` means undeliverable on current knowledge; `slack: 0` means delivered exactly at the deadline.
- An optional value is `null` when absent (`own.soc_ppm`, `own.temp_mk`, `peers[].advert`, `peers[].advert.ground_eta`, `peers[].last_heard`, `attempts[].peer` for a local attempt, `attempts[].evidence_at`, `history[].peer`, `history[].job`).
- A duration of `9223372036854775807` (`Dur::MAX`) in `own.service`, `own.backlog`, `peers[].advert.service` or `peers[].advert.backlog` means unbounded: the worker is paused. The text renders it as `unbounded`; the tensors set the matching `*_bounded` column to 0.
- Peers and jobs appear only as local aliases: `peers[].alias`, `attempts[].peer`, `history[].peer` and action targets are integers in `0..4`, rendered `p0`..`p3` in text; job aliases are integers rendered `j0`, `j1`, ... Enumerations are snake-case strings (`"receipt_timeout"`, `"limited"`, `"up"`).
- The routing key (`episode`, `node`, `seq`) is not in the record; it travels beside it.

## Changes from `oal.obs/1`

The layout name is now `oal.obs/2` and the schema digest covers every column's name and scale. Block names and ranks are unchanged. Every value is now in [-1, 1]: a signed quantity `x` (times are taken relative to `now`, so past times are negative) is `x/(|x|+k)`, a count or size `n` is `n/(n+k)`, parts per million are clamped to [0, 1], and an alias `a` is `(a+1)/4`. The `1/(1+dt)` "soon" and "recency" encodings and the ±16 clips are gone. A value column is 0 whenever its presence or `*_bounded` column is 0.

| Block | Width | Removed | Added |
|---|---|---|---|
| `self_job` | 32 → 105 | `clock_hours` (unbounded hours), `ground_eta_soon`, `deadline_slack`, `attempts_unknown`, `attempts_denied` | `clock` (squashed, `k` = 1 h); `trigger_*` one-hot (11); `backlog_bounded`, `service_bounded`; `hot_limit`; `payload_power`, `radio_power`; `route_known`, `route_via_peer`, `route_hops`, `route_eta_in`; `deadline_in`; two forecast slots `forecast{0,1}_{present, opens_in, closes_in, length, rate, issued_age}`; four attempt slots `attempt{0..3}_{present, local, peer, sent_age, unknown, confirmed, denied, completed, evidence_present, evidence_age, query_pending}` |
| `peers` | 12 → 27 | `link` (0, 0.5, 1), `queued_time`, `outstanding`, `advert_recency`, `ground_eta_soon` | `link_down`, `link_acquiring`, `link_up`; `delay`; `out_queue_bytes`, `inflight`, `pending`, `pending_bytes`; `heard_present`, `heard_age`; `advert_age`, `advert_received_age`; `workers`, `queue`, `reserved`; `backlog_bounded`, `service_bounded`; `eta_present`, `eta_in`, `hops` |
| `history` | 8 → 29 | `recency`, `kind_code`, `is_compute`, `is_negative` | `age`; `kind_*` one-hot (23); `has_peer` |
| `candidates` | 12 → 18 | `finish_soon`, `staged_soon`, `info_recency` | `procedure_id`; `finish_present`, `finish_in`; `staged_present`, `staged_in`; `slack_present`; `info_age_present`, `info_age`; `displaces_local` |

Kept with the same name, rescaled where noted: `self_job` `due_in`, `mode_*`, `config_gen`, `workers`, `busy`, `queue_len`, `backlog`, `service`, `throttle`, `soc_present`, `soc`, `reserve`, `temp_present`, `temp_margin`, `storage_free`, `terminals_free`, `staged_results`, `unplaced`, `lease`, `job_value`, `input_bytes`, `result_bytes`, `work`, `held_age`, `copies_outstanding`; `peers` `present`, `rate_out`, `rate_in`, `advert_present`, `spare_slots`, `backlog`, `service`; `history` `present`, `peer`, `is_job_in_hand`, `has_job`; `candidates` `run_local`, `offer`, `query`, `defer`, `procedure`, `target`, `duplicate`, `slack`, `energy`. The exact scale of every column is in `layout.json`.

The text codec now also prints `payload=…mW radio=…mW` on the `self` line, and prints `unbounded` for an unbounded `service` or `backlog`. JSON and canonical bytes are unchanged.
