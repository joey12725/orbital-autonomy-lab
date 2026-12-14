"""A pure-numpy stand-in for `oal_engine.BatchEnv` on a simplified six-satellite split.

`MockSplitEnv` speaks the engine's tensor layout (`oal.obs/2`, read from
crates/oal-contract/fixtures/layout.json at import) and the `BatchEnv` step
semantics from crates/README.md so learners, collectors and evaluation code can
be written and tested before the native module exists. It is a contract test
double and a learner smoke-test bed. **It is not the engine, and no number it
produces may be reported as a result.**

What the mock simulates, per episode, on the isolated island D-E-F:

- Cohort jobs released at the cut (time zero), most on one holder whose role
  rotates, a few on the other two nodes. Every job has value 1.
- One serial worker per node with its own true service time. One node, drawn
  after placement, is slowed by a fault that only it senses at first.
- Per-link input transfer times, an occasionally broken link, an offer that the
  receiver accepts only with buffer room, an acceptance acknowledgment that can
  be lost (the sender then retries and a duplicate attempt may run).
- Dated capacity advertisements per directed link. Their period and initial age
  are drawn independently of the sender's true load, so an old advertisement
  can be misleading.
- A per-node energy margin. Running and transferring jobs spend it. Crossing the
  reserve puts the node in a protective mode that halves its service rate.
- A return window that opens at the hidden reconnection time through one bridge
  node with a limited number of one-second result slots. Nodes only hold noisy
  forecasts of the reconnection time and the window size.

Terminal outcome: split delivery share = distinct jobs whose attempt finished
before reconnection and whose result was returned inside the window, divided by
the cohort size. Duplicate results consume return slots and earn nothing.

Deliberate simplifications: three nodes only (A-C and the relay are not
simulated), no thermal model (margin reported as 1.0), no partial transfers, no
same-instant rounds beyond the phase order, no cancellation, and acknowledgments
are the only messages that can be lost.

Extensions beyond crates/README.md that the Python side uses when present and
that the native module is asked to provide (see python/README.md):

- `DecisionBatch.time_us`: each row's decision time in microseconds.
- `env.last_applied`: i16 per row of the previous batch, the menu index actually
  applied after revalidation (the rule's choice after an abstention).
- `env.shapes`: the per-row shape of each block, without the batch axis.
- `env.observe()`: the current barrier's rows without advancing, required after
  `restore`.
- `env.reseed_future(episode, salt)`: redraw hidden future quantities of one
  restored episode, used to produce several plausible continuations of a fork.
- `outcomes()["decision_outcomes"]` and `outcomes()["end_time_us"]`.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import pickle
import struct
import tomllib
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from oal.env import (
    BLOCKS,
    OBS_DTYPES,
    DecisionBatch,
    LayoutEncoder,
    Shapes,
    contract_layout,
    layout_feature_names,
    layout_shapes,
    obs_shapes,
)

US = 1_000_000

# The mock speaks the engine's tensor layout, read from the committed layout
# document crates/oal-contract/fixtures/layout.json (or, when the package is not
# run from a checkout, from the native module) at import, so its block shapes,
# column names and scales cannot drift from the contract. Columns the mock has no
# counterpart for stay 0, which every scale reads as "absent" or "none".
# Nothing outside this module may rely on the widths: learners read `env.shapes`,
# and `MockSplitEnv(shapes=...)` pads every block to a wider layout to prove it.
LAYOUT = contract_layout()
MOCK_SCHEMA = LAYOUT["schema"]
_LAYOUT_SHAPES = layout_shapes(LAYOUT)
SELF_DIM = _LAYOUT_SHAPES["self_job"][0]
MAX_PEERS, PEER_DIM = _LAYOUT_SHAPES["peers"]
HIST_LEN, HIST_DIM = _LAYOUT_SHAPES["history"]
MAX_CANDIDATES, CAND_DIM = _LAYOUT_SHAPES["candidates"]
MOCK_SHAPES: Shapes = dict(_LAYOUT_SHAPES)

# ----------------------------------------------------------------------------
# Stateless keyed random draws, keyed by (seed, process, subject..., index).
# ----------------------------------------------------------------------------

_M64 = (1 << 64) - 1


def _splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _M64
    return x ^ (x >> 31)


def keyed_u64(*parts: int) -> int:
    """A 64-bit hash of integer parts. Identical parts give identical draws."""
    h = 0x6A09E667F3BCC909
    for p in parts:
        h = _splitmix(h ^ (int(p) & _M64))
    return h


def keyed_uniform(*parts: int) -> float:
    """A uniform draw in [0, 1) keyed by integer parts."""
    return (keyed_u64(*parts) >> 11) * (1.0 / (1 << 53))


# Random processes. A draw from one process never shifts another's.
P_SETUP = 1
P_ACK_LOSS = 2
P_ADV_JITTER = 3
P_FUTURE = 4

# Event phases, in commit order (crates/README.md "Event order").
PH_FINISH, PH_CHANGE, PH_DELIVER, PH_TIMEOUT, PH_APPLY, PH_DECIDE = range(6)

# Event kinds.
K_FINISH = 0
K_ADV_SEND = 1
K_END = 2
K_XFER_ARRIVE = 3
K_ACK = 4
K_NACK = 5
K_ADV_ARRIVE = 6
K_RESULT_NOTE = 7
K_ACK_TIMEOUT = 8
K_DECIDE = 9

# History event types (one-hot columns 2..7 of the history array).
H_LOCAL, H_OFFER, H_DEFER, H_FINISHED, H_OFFER_RESULT, H_AD = range(6)

# Menu layout used by the mock: run here, offer to alias 0..1, defer.
SLOT_LOCAL = 0
SLOT_OFFER0 = 1
SLOT_DEFER = 3

ROLES = ("D", "E", "F")
ASSET_IDS = (3, 4, 5)  # parent asset IDs bound to roles D, E, F in the mock

# Column names per feature block, in layout order (the form `env.feature_names` takes).
FEATURE_NAMES = layout_feature_names(LAYOUT)
_ENCODE = LayoutEncoder(LAYOUT)

# A nominal input size, so a mock transfer time can be stated as a link rate.
MOCK_INPUT_BYTES = 10_000_000

# How the mock's history events map onto the layout's event kinds.
#   H_LOCAL: decided (job committed here)    H_DEFER: decided (no job named)
#   H_OFFER: offer_sent (peer, job)          H_OFFER_RESULT: accepted (+1) / denied (-1)
#   H_FINISHED: finished (job)               H_AD: advert (peer)
_HIST_KIND = {
    H_LOCAL: "kind_decided",
    H_DEFER: "kind_decided",
    H_OFFER: "kind_offer_sent",
    H_FINISHED: "kind_finished",
    H_AD: "kind_advert",
}


@dataclass(frozen=True)
class MockConfig:
    """Parameter ranges of the mock split. All numbers are illustrative."""

    holder_jobs: tuple[int, int] = (12, 22)
    other_jobs: tuple[int, int] = (0, 4)
    service_s: tuple[float, float] = (40.0, 110.0)
    fault_multiplier: tuple[float, float] = (1.5, 3.0)
    transfer_s: tuple[float, float] = (3.0, 15.0)
    broken_link_prob: float = 0.15
    ack_s: float = 1.0
    ack_timeout_margin_s: float = 10.0
    ack_loss_prob: tuple[float, float] = (0.0, 0.1)
    result_hop_s: float = 1.0
    reconnect_s: tuple[float, float] = (420.0, 720.0)
    reconnect_forecast_error_s: float = 90.0
    window_results: tuple[int, int] = (10, 40)
    result_slot_s: float = 1.0
    advert_periods_s: tuple[float, ...] = (15.0, 60.0, 180.0, 400.0)
    advert_initial_age_s: tuple[float, float] = (0.0, 240.0)
    advert_latency_s: tuple[float, float] = (1.0, 3.0)
    energy_margin: tuple[float, float] = (0.2, 1.0)
    run_energy: float = 0.06
    send_energy: float = 0.015
    receive_energy: float = 0.01
    buffer_jobs: int = 6
    decide_gap_s: float = 5.0
    defer_s: float = 45.0

    @classmethod
    def from_manifest(cls, manifest: str | Path | None) -> MockConfig:
        """Read an optional `[mock]` table from a TOML manifest. Other tables are ignored."""
        if manifest is None:
            return cls()
        path = Path(manifest)
        if not path.is_file():
            raise FileNotFoundError(f"manifest not found: {path}")
        with path.open("rb") as f:
            table = tomllib.load(f).get("mock", {})
        known = {f.name for f in fields(cls)}
        unknown = set(table) - known
        if unknown:
            raise ValueError(f"unknown [mock] keys in {path}: {sorted(unknown)}")
        kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in table.items()}
        return cls(**kwargs)


# ----------------------------------------------------------------------------
# One episode
# ----------------------------------------------------------------------------


class _Node:
    def __init__(self, idx: int):
        self.idx = idx
        self.asset = ASSET_IDS[idx]
        self.role = ROLES[idx]
        self.nominal_us = 0
        self.service_us = 0
        self.energy = 1.0
        self.protective = False
        self.crossed_at: int | None = None
        self.run_queue: deque = deque()  # (job, attempt, origin or -1)
        self.busy: tuple | None = None
        self.busy_until = 0
        self.undecided: deque = deque()  # (job, attempt)
        self.decide_at: int | None = None
        self.seq = 0
        self.evseq = 0
        self.xfer = 0
        self.history: deque = deque(maxlen=HIST_LEN)  # (time, type, value)
        self.ads: dict[int, list] = {}  # peer -> [sampled, received, queue, service_us, energy]
        self.open_jobs: dict[int, dict[int, str]] = {}  # peer -> job -> "inflight" | "accepted"
        self.pending_xfer: dict[int, list] = {}  # xfer id -> [job, attempt, peer, resolved]
        self.rejections: dict[int, int] = {}
        self.receipts: dict[int, int] = {}
        self.link_free_at: dict[int, int] = {}
        self.completed = 0


class _Episode:
    """State of one mock episode. Pickled whole by `snapshot`."""

    def __init__(self, seed: int, cfg: MockConfig, controlled: frozenset[str]):
        self.seed = int(seed)
        self.cfg = cfg
        self.controlled = controlled
        self.salt = 0
        self.heap: list = []
        self.env_evseq = 0
        self.chain = b"\x00" * 32
        self.ended = False
        self.end_time = 0
        self.results: list[tuple[int, int, int, int]] = []  # (finish, executor, job, attempt)
        self.decision_log: list[tuple[int, int, int, int, int]] = []  # asset, seq, job, executor, t
        self.decisions = 0
        self.fallbacks = 0
        self.abstentions = 0
        # (sender, receiver, job, attempt, lost) for every accepted transfer.
        self.ack_draws: list[tuple[int, int, int, int, bool]] = []
        self.pending: list[dict] = []  # rows of the current barrier, node order
        self.pending_rule: list[tuple[int, int]] = []  # (node, rule choice) for uncontrolled
        self.now = 0
        self._setup()

    # -- randomness ---------------------------------------------------------

    def _u(self, process: int, *parts: int) -> float:
        return keyed_uniform(self.seed, process, *parts)

    def _range(self, lo_hi, *parts: int) -> float:
        lo, hi = lo_hi
        return lo + (hi - lo) * self._u(P_SETUP, *parts)

    def _int_range(self, lo_hi, *parts: int) -> int:
        lo, hi = lo_hi
        return lo + int(self._u(P_SETUP, *parts) * (hi - lo + 1))

    # -- setup --------------------------------------------------------------

    def _setup(self) -> None:
        c = self.cfg
        self.nodes = [_Node(i) for i in range(3)]
        self.holder = int(self._u(P_SETUP, 1) * 3)
        job = 0
        for n in self.nodes:
            count = (
                self._int_range(c.holder_jobs, 2, n.idx)
                if n.idx == self.holder
                else self._int_range(c.other_jobs, 3, n.idx)
            )
            for _ in range(count):
                n.undecided.append((job, 0))
                job += 1
        self.num_jobs = job
        self.fault_node = int(self._u(P_SETUP, 4) * 3)
        for n in self.nodes:
            n.nominal_us = int(self._range(c.service_s, 5, n.idx) * US)
            mult = self._range(c.fault_multiplier, 6) if n.idx == self.fault_node else 1.0
            n.service_us = int(n.nominal_us * mult)
            n.energy = self._range(c.energy_margin, 7, n.idx)
        self.tx_us = {}
        self.link_up = {}
        for a in range(3):
            for b in range(a + 1, 3):
                t = int(self._range(c.transfer_s, 8, a, b) * US)
                up = self._u(P_SETUP, 9, a, b) >= c.broken_link_prob
                for x, y in ((a, b), (b, a)):
                    self.tx_us[(x, y)] = t
                    self.link_up[(x, y)] = up
        self.ack_loss = self._range(c.ack_loss_prob, 10)
        self.t_ret = int(self._range(c.reconnect_s, 11) * US)
        err = c.reconnect_forecast_error_s
        self.t_fc = max(US, self.t_ret + int(self._range((-err, err), 12) * US))
        self.window = self._int_range(c.window_results, 13)
        self.window_fc = max(1, round(self.window * self._range((0.7, 1.3), 14)))
        self.bridge = int(self._u(P_SETUP, 15) * 3)
        self.deadline = self.t_ret + int(self.window * c.result_slot_s * US)
        # Advertisements: a pre-cut advertisement of independent age and content,
        # then periodic fresh ones on intact links.
        for s in self.nodes:
            for r in self.nodes:
                if s.idx == r.idx:
                    continue
                r.open_jobs[s.idx] = {}
                r.rejections[s.idx] = 0
                r.receipts[s.idx] = 0
                r.link_free_at[s.idx] = 0
                age = int(self._range(c.advert_initial_age_s, 16, s.idx, r.idx) * US)
                if age < 20 * US:
                    queue = len(s.undecided)
                else:  # an older pre-cut state, unrelated to the current load
                    queue = int(self._u(P_SETUP, 17, s.idx, r.idx) * 9)
                r.ads[s.idx] = [-age, -age, queue, s.nominal_us, s.energy]
                if self.link_up[(s.idx, r.idx)]:
                    periods = c.advert_periods_s
                    k = int(self._u(P_SETUP, 18, s.idx, r.idx) * len(periods))
                    period = int(periods[k] * US)
                    phase = int(self._u(P_SETUP, 19, s.idx, r.idx) * period)
                    self._push(phase, PH_CHANGE, K_ADV_SEND, s.idx, r.idx, period)
        for n in self.nodes:
            if n.undecided:
                self._schedule_decision(n, 0)
        self._push(self.deadline, PH_CHANGE, K_END, 3, 0, None)

    # -- event queue --------------------------------------------------------

    def _push(self, t: int, phase: int, kind: int, owner: int, subject: int, payload) -> None:
        if owner < 3:
            seq = self.nodes[owner].evseq
            self.nodes[owner].evseq += 1
        else:
            seq = self.env_evseq
            self.env_evseq += 1
        heapq.heappush(self.heap, (t, phase, kind, owner, subject, seq, payload))

    def _commit(self, t: int, kind: int, owner: int, subject: int, extra: int = 0) -> None:
        rec = struct.pack("<qiiiq", t, kind, owner, subject, extra)
        self.chain = hashlib.blake2b(self.chain + rec, digest_size=32).digest()

    def _schedule_decision(self, n: _Node, t: int) -> None:
        if n.undecided and n.decide_at is None:
            n.decide_at = t
            self._push(t, PH_DECIDE, K_DECIDE, n.idx, 0, None)

    def _spend(self, n: _Node, amount: float, t: int) -> None:
        n.energy -= amount
        if n.energy < 0.0 and not n.protective:
            n.protective = True
            n.crossed_at = t
            n.service_us *= 2
            self._commit(t, 100, n.idx, 0)

    def _start(self, n: _Node, t: int) -> None:
        if n.busy is None and n.run_queue:
            job, attempt, origin = n.run_queue.popleft()
            self._spend(n, self.cfg.run_energy, t)
            n.busy = (job, attempt, origin)
            n.busy_until = t + n.service_us
            self._push(n.busy_until, PH_FINISH, K_FINISH, n.idx, job, None)

    # -- advancing ----------------------------------------------------------

    def advance(self) -> None:
        """Run to the next barrier with a controlled decision, or to the end."""
        c = self.cfg
        while self.heap:
            t, _, kind, owner, subject, _, payload = self.heap[0]
            if t > self.deadline:
                break
            if kind == K_DECIDE:
                deciders = []
                while self.heap and self.heap[0][0] == t and self.heap[0][2] == K_DECIDE:
                    ev = heapq.heappop(self.heap)
                    node = self.nodes[ev[3]]
                    node.decide_at = None
                    if node.undecided:
                        deciders.append(node)
                if not deciders:
                    continue
                self.now = t
                deciders.sort(key=lambda n: n.asset)
                rows = [self._observe(n, t) for n in deciders]
                self.pending = [r for r in rows if r["controlled"]]
                self.pending_rule = [(r["node"], r["rule"]) for r in rows if not r["controlled"]]
                if self.pending:
                    return
                self._apply_all([], t)
                continue
            heapq.heappop(self.heap)
            self.now = t
            self._commit(t, kind, owner, subject)
            if kind == K_END:
                break
            node = self.nodes[owner] if owner < 3 else None
            if kind == K_FINISH:
                job, attempt, origin = node.busy
                node.busy = None
                node.completed += 1
                self.results.append((t, node.idx, job, attempt))
                node.history.append((t, H_FINISHED, 1.0))
                if origin >= 0:
                    self._push(
                        t + int(c.result_hop_s * US),
                        PH_DELIVER,
                        K_RESULT_NOTE,
                        origin,
                        node.idx,
                        job,
                    )
                self._start(node, t)
            elif kind == K_ADV_SEND:
                period = payload
                load = len(node.run_queue) + len(node.undecided) + (node.busy is not None)
                lat_lo, lat_hi = c.advert_latency_s
                u = keyed_uniform(self.seed, P_ADV_JITTER, self.salt, owner, subject, t)
                arrive = t + int((lat_lo + (lat_hi - lat_lo) * u) * US)
                content = (t, load, node.service_us, node.energy)
                self._push(arrive, PH_DELIVER, K_ADV_ARRIVE, subject, owner, content)
                self._push(t + period, PH_CHANGE, K_ADV_SEND, owner, subject, period)
            elif kind == K_ADV_ARRIVE:
                sampled, load, service, energy = payload
                node.ads[subject] = [sampled, t, load, service, energy]
                node.history.append((t, H_AD, (self._alias(node, subject) + 1) / MAX_PEERS))
            elif kind == K_XFER_ARRIVE:
                sender, xid, job, attempt = payload
                self._spend(node, c.receive_energy, t)
                ack_t = t + int(c.ack_s * US)
                if len(node.run_queue) + (node.busy is not None) < c.buffer_jobs:
                    node.run_queue.append((job, attempt, sender))
                    self._start(node, t)
                    # Keyed by what the transfer is, not by the sender's transfer
                    # counter, so forks that differ in earlier choices draw the same
                    # loss for the same physical transfer.
                    lost = (
                        keyed_uniform(self.seed, P_ACK_LOSS, self.salt, sender, owner, job, attempt)
                        < self.ack_loss
                    )
                    self.ack_draws.append((sender, owner, job, attempt, lost))
                    if not lost:
                        self._push(ack_t, PH_DELIVER, K_ACK, sender, owner, xid)
                else:
                    self._push(ack_t, PH_DELIVER, K_NACK, sender, owner, xid)
            elif kind == K_ACK:
                rec = node.pending_xfer[payload]
                if not rec[3]:
                    rec[3] = True
                    node.open_jobs[subject][rec[0]] = "accepted"
                    node.history.append((t, H_OFFER_RESULT, 1.0))
            elif kind in (K_NACK, K_ACK_TIMEOUT):
                rec = node.pending_xfer[payload]
                if not rec[3]:
                    rec[3] = True
                    peer = rec[2]
                    node.open_jobs[peer].pop(rec[0], None)
                    if kind == K_NACK:
                        node.rejections[peer] += 1
                    node.undecided.append((rec[0], rec[1] + 1))
                    node.history.append((t, H_OFFER_RESULT, -1.0))
                    self._schedule_decision(node, t)
            elif kind == K_RESULT_NOTE:
                node.receipts[subject] += 1
                node.open_jobs[subject].pop(payload, None)
        self._finish()

    def _finish(self) -> None:
        self.ended = True
        self.end_time = self.deadline
        self.pending = []
        self.pending_rule = []

    # -- observation ----------------------------------------------------------

    def _peers_of(self, n: _Node) -> list[int]:
        return sorted((p for p in range(3) if p != n.idx), key=lambda p: self.nodes[p].asset)

    def _alias(self, n: _Node, peer: int) -> int:
        return self._peers_of(n).index(peer)

    def _observe(self, n: _Node, t: int) -> dict:
        """One decision row in the contract layout (`LAYOUT`). Raw values are in the
        units each column's scale names (microseconds, jobs, ppm, ...) and are encoded
        by that scale; the menu estimates and the rule's choice use the raw values."""
        c = self.cfg
        _, attempt = n.undecided[0]
        peers = self._peers_of(n)
        open_inflight = {p: sum(v == "inflight" for v in n.open_jobs[p].values()) for p in peers}
        open_accepted = {p: sum(v == "accepted" for v in n.open_jobs[p].values()) for p in peers}
        busy_rem = (n.busy_until - t) if n.busy is not None else 0
        slot_us = int(c.result_slot_s * US)
        window_us = self.window_fc * slot_us
        hop = int(c.result_hop_s * US)
        own_hop = 0 if self.bridge == n.idx else hop
        sj = _ENCODE.row(
            "self_job",
            {
                "clock": t,
                "due_in": 0,
                "trigger_continue": True,
                "mode_nominal": not n.protective,
                "mode_limited": n.protective,
                "workers": 1,
                "busy": int(n.busy is not None),
                "queue_len": len(n.run_queue),
                "backlog_bounded": True,
                "backlog": busy_rem + len(n.run_queue) * n.service_us,
                "service_bounded": True,
                "service": n.service_us,
                "throttle": 1e6 * n.nominal_us / max(n.service_us, 1),
                "soc_present": True,
                "soc": 1e6 * n.energy,
                "reserve": 0,
                "staged_results": n.completed,
                "unplaced": len(n.undecided),
                "route_known": True,
                "route_via_peer": self.bridge != n.idx,
                "route_hops": 0 if self.bridge == n.idx else 1,
                "route_eta_in": self.t_fc - t + own_hop,
                "job_value": 1,
                "deadline_in": self.t_fc + window_us - t,
                "copies_outstanding": attempt,
                "forecast0_present": True,
                "forecast0_opens_in": self.t_fc - t,
                "forecast0_closes_in": self.t_fc + window_us - t,
                "forecast0_length": window_us,
            },
        )
        pe = np.zeros((MAX_PEERS, PEER_DIM), np.float32)
        cand = np.zeros((MAX_CANDIDATES, CAND_DIM), np.float32)
        valid = np.zeros(MAX_CANDIDATES, bool)
        # Run here.
        local_ahead = len(n.run_queue) + (n.busy is not None)
        local_finish = t + busy_rem + len(n.run_queue) * n.service_us + n.service_us
        est = {SLOT_LOCAL: (local_finish, own_hop, None, c.run_energy)}
        valid[SLOT_LOCAL] = True
        for a, p in enumerate(peers):
            sampled, received, load, service, _energy = n.ads[p]
            up = self.link_up[(n.idx, p)]
            mine = len(n.open_jobs[p])
            tx = self.tx_us[(n.idx, p)]
            rate = MOCK_INPUT_BYTES / (tx / US)
            pe[a] = _ENCODE.row(
                "peers",
                {
                    "present": True,
                    "link_up": up,
                    "link_down": not up,
                    "rate_out": rate,
                    "rate_in": rate,
                    "inflight": open_inflight[p],
                    "pending": open_accepted[p],
                    "heard_present": True,
                    "heard_age": t - received,
                    "advert_present": True,
                    "advert_age": t - sampled,
                    "advert_received_age": t - received,
                    "workers": 1,
                    "queue": load,
                    "backlog_bounded": True,
                    "backlog": load * service,
                    "service_bounded": True,
                    "service": service,
                    "eta_present": self.bridge == p,
                    "eta_in": self.t_fc - t if self.bridge == p else None,
                    "hops": 0 if self.bridge == p else 1,
                },
            )
            age = t - sampled
            start = max(t, n.link_free_at[p]) + tx
            backlog = max(0, load * service - age)
            finish = start + backlog + mine * service + service
            slot = SLOT_OFFER0 + a
            est[slot] = (finish, 0 if self.bridge == p else hop, age, c.send_energy)
            valid[slot] = up
        defer_us = int(c.defer_s * US)
        est[SLOT_DEFER] = (local_finish + defer_us, own_hop, None, 0.0)
        valid[SLOT_DEFER] = t + defer_us < self.t_fc
        for slot, (finish, rhop, age, energy) in est.items():
            offer = 0 < slot < SLOT_DEFER
            cand[slot] = _ENCODE.row(
                "candidates",
                {
                    "run_local": slot == SLOT_LOCAL,
                    "offer": offer,
                    "defer": slot == SLOT_DEFER,
                    "target": slot - SLOT_OFFER0 if offer else None,
                    "finish_present": True,
                    "finish_in": finish - t,
                    "staged_present": True,
                    "staged_in": finish + rhop - t,
                    "slack_present": True,
                    "slack": self.t_fc + window_us - finish - rhop,
                    "info_age_present": age is not None,
                    "info_age": age,
                    # The mock's energy fraction of a notional 10 kJ store, in uJ.
                    "energy": energy * 1e10,
                    "displaces_local": slot == SLOT_LOCAL and local_ahead > 0,
                },
            )
        hist = np.zeros((HIST_LEN, HIST_DIM), np.float32)
        events = list(n.history)
        offset = HIST_LEN - len(events)
        for i, (ht, htype, value) in enumerate(events):
            if htype == H_OFFER_RESULT:
                kind = "kind_accepted" if value > 0 else "kind_denied"
            else:
                kind = _HIST_KIND[htype]
            alias = round(value * MAX_PEERS) - 1 if htype in (H_OFFER, H_AD) else None
            hist[offset + i] = _ENCODE.row(
                "history",
                {
                    "present": True,
                    "age": t - ht,
                    kind: True,
                    "has_peer": alias is not None,
                    "peer": alias,
                    "has_job": htype not in (H_AD, H_DEFER),
                },
            )
        # The manifest rule used for uncontrolled nodes, abstentions and invalid
        # choices: earliest locally estimated finish among run and offer entries.
        best, best_finish = SLOT_DEFER, None
        for slot in sorted(est):
            if slot == SLOT_DEFER or not valid[slot]:
                continue
            if best_finish is None or est[slot][0] < best_finish:
                best, best_finish = slot, est[slot][0]
        if best_finish is None and not valid[SLOT_DEFER]:
            best = SLOT_LOCAL
        return {
            "node": n.idx,
            "asset": n.asset,
            "seq": n.seq,
            "time": t,
            "controlled": n.role in self.controlled,
            "self_job": sj,
            "peers": pe,
            "history": hist,
            "candidates": cand,
            "valid": valid,
            "rule": best,
        }

    # -- applying choices -----------------------------------------------------

    def apply(self, choices: list[int]) -> list[int]:
        """Apply choices for the pending controlled rows; return the applied menu indices."""
        applied = []
        work = []
        for row, ch in zip(self.pending, choices):
            ch = int(ch)
            if ch == -1:
                self.abstentions += 1
                self.fallbacks += 1
                use = row["rule"]
            elif not (0 <= ch < MAX_CANDIDATES) or not row["valid"][ch]:
                raise ValueError(f"choice {ch} is not -1 or a valid menu entry")
            else:
                use = ch
            applied.append(use)
            work.append((row["node"], use))
        work.extend(self.pending_rule)
        work.sort(key=lambda w: self.nodes[w[0]].asset)
        self._apply_all(work, self.now)
        self.pending = []
        self.pending_rule = []
        return applied

    def _apply_all(self, work: list[tuple[int, int]], t: int) -> None:
        c = self.cfg
        if not work:
            work = sorted(self.pending_rule, key=lambda w: self.nodes[w[0]].asset)
            self.pending_rule = []
        for idx, slot in work:
            n = self.nodes[idx]
            self.decisions += 1
            job, attempt = n.undecided[0]
            self._commit(t, 200 + slot, idx, job, n.seq)
            n.seq += 1
            gap = int(c.decide_gap_s * US)
            if slot == SLOT_LOCAL:
                n.undecided.popleft()
                n.run_queue.append((job, attempt, -1))
                n.history.append((t, H_LOCAL, 1.0))
                self.decision_log.append((n.asset, n.seq - 1, job, idx, t))
                self._start(n, t)
                self._schedule_decision(n, t + gap)
            elif slot == SLOT_DEFER:
                n.history.append((t, H_DEFER, 1.0))
                self.decision_log.append((n.asset, n.seq - 1, job, idx, t))
                self._schedule_decision(n, t + int(c.defer_s * US))
            else:
                alias = slot - SLOT_OFFER0
                p = self._peers_of(n)[alias]
                n.undecided.popleft()
                xid = n.xfer
                n.xfer += 1
                start = max(t, n.link_free_at[p])
                arrive = start + self.tx_us[(idx, p)]
                n.link_free_at[p] = arrive
                self._spend(n, c.send_energy, t)
                n.pending_xfer[xid] = [job, attempt, p, False]
                n.open_jobs[p][job] = "inflight"
                timeout = arrive + int((c.ack_s + c.ack_timeout_margin_s) * US)
                self._push(arrive, PH_DELIVER, K_XFER_ARRIVE, p, idx, (idx, xid, job, attempt))
                self._push(timeout, PH_TIMEOUT, K_ACK_TIMEOUT, idx, p, xid)
                n.history.append((t, H_OFFER, (alias + 1) / MAX_PEERS))
                self.decision_log.append((n.asset, n.seq - 1, job, p, t))
                self._schedule_decision(n, t + gap)

    # -- outcome --------------------------------------------------------------

    def outcome(self, slot: int) -> dict:
        c = self.cfg
        hop = int(c.result_hop_s * US)
        slot_us = int(c.result_slot_s * US)
        staged = []
        for finish, executor, job, attempt in self.results:
            ready = finish + (0 if executor == self.bridge else hop)
            if ready <= self.deadline:
                staged.append((ready, job, executor, attempt, finish))
        staged.sort()
        server = self.t_ret
        delivered_any, qualifying = set(), set()
        for ready, job, _, _, finish in staged:
            done = max(server, ready) + slot_us
            if done > self.deadline:
                break
            server = done
            delivered_any.add(job)
            if finish <= self.t_ret:
                qualifying.add(job)
        n_jobs = max(self.num_jobs, 1)
        finished_in_isolation = {job for finish, _, job, _ in self.results if finish <= self.t_ret}
        distinct = {job for _, _, job, _ in self.results}
        decision_outcomes = {
            (asset, seq): (job in qualifying, self.nodes[executor].crossed_at is not None)
            for asset, seq, job, executor, _ in self.decision_log
        }
        return {
            "episode": slot,
            "seed": self.seed,
            "split_share": len(qualifying) / n_jobs,
            "on_time_share": len(delivered_any) / n_jobs,
            "offered_value": float(self.num_jobs),
            "decisions": self.decisions,
            "fallbacks": self.fallbacks,
            "hard_violations": 0,
            "digest": self.chain.hex(),
            "abstentions": self.abstentions,
            "finished_in_isolation": len(finished_in_isolation) / n_jobs,
            "duplicates": len(self.results) - len(distinct),
            "reserve_crossings": sum(n.crossed_at is not None for n in self.nodes),
            "end_time_us": self.end_time,
            "decision_outcomes": decision_outcomes,
        }

    def reseed(self, salt: int) -> None:
        """Redraw hidden future quantities: lost acknowledgments, advertisement
        latency and, if not yet reached, the reconnection time and window size."""
        self.salt = int(salt) & _M64
        if self.salt == 0:
            return
        c = self.cfg
        if self.now < self.t_ret:
            # Draw from the range consistent with the nodes' forecasts and the prior.
            err = c.reconnect_forecast_error_s * US
            lo = max(c.reconnect_s[0] * US, self.t_fc - err, self.now + US)
            hi = max(min(c.reconnect_s[1] * US, self.t_fc + err), lo)
            u = keyed_uniform(self.seed, P_FUTURE, self.salt, 1)
            self.t_ret = int(lo + (hi - lo) * u)
            u = keyed_uniform(self.seed, P_FUTURE, self.salt, 2)
            lo_w = max(c.window_results[0], int(np.ceil(self.window_fc / 1.3)))
            hi_w = max(min(c.window_results[1], int(self.window_fc / 0.7)), lo_w)
            self.window = lo_w + int(u * (hi_w - lo_w + 1))
            self.deadline = self.t_ret + int(self.window * c.result_slot_s * US)
            self.heap = [ev for ev in self.heap if ev[2] != K_END]
            heapq.heapify(self.heap)
            self._push(self.deadline, PH_CHANGE, K_END, 3, 0, None)


# ----------------------------------------------------------------------------
# The batched environment
# ----------------------------------------------------------------------------


class MockSplitEnv:
    """Pure-Python implementation of the `oal_engine.BatchEnv` contract on the mock split."""

    is_mock = True

    def __init__(
        self,
        num_episodes: int,
        controlled: str | list[str] = "all",
        workers: int = 0,
        config: MockConfig | None = None,
        shapes: Shapes | None = None,
    ):
        """`shapes` pads every block to a wider layout (zeros, padding never valid),
        so learners can be checked against a layout they were not written for."""
        if num_episodes < 1:
            raise ValueError("num_episodes must be positive")
        self.config = config or MockConfig()
        if controlled == "all":
            self._controlled = frozenset(ROLES)
        else:
            unknown = set(controlled) - set(ROLES)
            if unknown:
                raise ValueError(f"unknown roles {sorted(unknown)}; mock roles are {ROLES}")
            self._controlled = frozenset(controlled)
        self.num_episodes = int(num_episodes)
        self.workers = workers
        self.shapes = obs_shapes(MOCK_SHAPES if shapes is None else shapes)
        for k in BLOCKS:
            if any(w < m for w, m in zip(self.shapes[k], MOCK_SHAPES[k], strict=True)):
                raise ValueError(f"{k}: shape {self.shapes[k]} is narrower than the mock's")
        # Column names per block in layout order, as the native module gives them.
        self.feature_names = {
            k: list(cols) + [f"pad_{i}" for i in range(len(cols), self.shapes[k][-1])]
            for k, cols in FEATURE_NAMES.items()
        }
        blob = json.dumps(
            {
                "schema": MOCK_SCHEMA,
                "names": self.feature_names,
                "shapes": self.shapes,
                "backend": "mock",
            },
            sort_keys=True,
        ).encode()
        self.schema_digest = "mock-" + hashlib.blake2b(blob, digest_size=16).hexdigest()
        self._episodes: list[_Episode | None] = [None] * self.num_episodes
        self._reported = [True] * self.num_episodes
        self._rows: list[tuple[int, int]] = []
        self._stale = True
        self.last_applied = np.zeros(0, np.int16)

    @property
    def done(self) -> np.ndarray:
        return np.array([e is None or e.ended for e in self._episodes], bool)

    def reset(self, seeds) -> DecisionBatch:
        seeds = np.asarray(seeds, dtype=np.uint64).reshape(-1)
        if seeds.shape[0] != self.num_episodes:
            raise ValueError(f"reset needs {self.num_episodes} seeds, got {seeds.shape[0]}")
        for i, s in enumerate(seeds):
            ep = _Episode(int(s), self.config, self._controlled)
            ep.advance()
            self._episodes[i] = ep
            self._reported[i] = False
        self.last_applied = np.zeros(0, np.int16)
        return self.observe()

    def reset_episodes(self, indices, seeds) -> DecisionBatch:
        """Restart the listed slots from new seeds; return the whole current batch."""
        indices = [int(i) for i in np.asarray(indices).reshape(-1)]
        seeds = np.asarray(seeds, dtype=np.uint64).reshape(-1)
        if len(indices) != len(seeds):
            raise ValueError(f"{len(indices)} indices but {len(seeds)} seeds")
        if len(set(indices)) != len(indices) or any(
            not 0 <= i < self.num_episodes for i in indices
        ):
            raise ValueError("indices must be distinct slots in range")
        for i, s in zip(indices, seeds):
            ep = _Episode(int(s), self.config, self._controlled)
            ep.advance()
            self._episodes[i] = ep
            self._reported[i] = False
        return self.observe()

    def step(self, choices) -> DecisionBatch:
        if self._stale:
            raise RuntimeError("call observe() after restore() before step()")
        choices = np.asarray(choices).reshape(-1)
        if choices.shape[0] != len(self._rows):
            raise ValueError(f"expected {len(self._rows)} choices, got {choices.shape[0]}")
        if choices.size and choices.dtype.kind not in "iu":
            raise ValueError("choices must be integers")
        for k, ((slot, node), c) in enumerate(zip(self._rows, choices)):
            row = next(r for r in self._episodes[slot].pending if r["node"] == node)
            if c != -1 and not (0 <= c < MAX_CANDIDATES and row["valid"][c]):
                raise ValueError(f"row {k}: choice {c} is not -1 or a valid menu entry")
        applied = np.zeros(len(self._rows), np.int16)
        i = 0
        while i < len(self._rows):
            slot = self._rows[i][0]
            j = i
            while j < len(self._rows) and self._rows[j][0] == slot:
                j += 1
            applied[i:j] = self._episodes[slot].apply([int(c) for c in choices[i:j]])
            self._episodes[slot].advance()
            i = j
        self.last_applied = applied
        return self.observe()

    def observe(self) -> DecisionBatch:
        """Rows of the current barrier of every unfinished episode, without advancing."""
        rows, meta = [], []
        for slot, ep in enumerate(self._episodes):
            if ep is None or ep.ended:
                continue
            for r in ep.pending:
                rows.append(r)
                meta.append((slot, r))
        self._rows = [(slot, r["node"]) for slot, r in meta]
        self._stale = False
        b = len(rows)
        if b == 0:
            return DecisionBatch.empty(self.shapes)
        arrays = {"keys": np.array([[slot, r["asset"], r["seq"]] for slot, r in meta], np.uint64)}
        for k in BLOCKS[1:]:
            native = np.stack([r[k] for r in rows])
            if native.shape[1:] == self.shapes[k]:
                arrays[k] = native
                continue
            out = np.zeros((b, *self.shapes[k]), OBS_DTYPES[k])
            out[(slice(None), *(slice(0, w) for w in native.shape[1:]))] = native
            arrays[k] = out
        return DecisionBatch(**arrays, time_us=np.array([r["time"] for r in rows], np.int64))

    def outcomes(self) -> dict[str, np.ndarray]:
        out = []
        for slot, ep in enumerate(self._episodes):
            if ep is not None and ep.ended and not self._reported[slot]:
                out.append(ep.outcome(slot))
                self._reported[slot] = True
        return _stack_outcomes(out)

    def records_json(self, rows=None) -> list[str]:
        batch = self.observe()
        idx = range(len(batch)) if rows is None else rows
        recs = []
        for i in idx:
            rec = {"schema": MOCK_SCHEMA, "backend": "mock", "time_us": int(batch.time_us[i])}
            for name, cols in self.feature_names.items():
                arr = getattr(batch, name)[i]
                if arr.ndim == 1:
                    rec[name] = {c: round(float(v), 6) for c, v in zip(cols, arr)}
                else:
                    rec[name] = [{c: round(float(v), 6) for c, v in zip(cols, r)} for r in arr]
            rec["valid"] = [bool(v) for v in batch.valid[i]]
            recs.append(json.dumps(rec, sort_keys=True))
        return recs

    def snapshot(self, episode: int) -> bytes:
        ep = self._episodes[episode]
        if ep is None:
            raise ValueError(f"episode {episode} has not been reset")
        return pickle.dumps(ep, protocol=5)

    def restore(self, episode: int, blob: bytes) -> None:
        ep = pickle.loads(blob)
        if not isinstance(ep, _Episode):
            raise TypeError("not a mock episode snapshot")
        self._episodes[episode] = ep
        self._reported[episode] = ep.ended
        self._stale = True

    def reseed_future(self, episode: int, salt: int) -> None:
        """Redraw hidden future quantities of one episode (fork continuations)."""
        self._episodes[episode].reseed(salt)
        self._stale = True

    @property
    def layout(self) -> dict:
        """The tensor layout document the mock encodes with (the engine's, from
        crates/oal-contract/fixtures/layout.json), as `NativeEnv.layout` gives it."""
        return json.loads(self.layout_json)

    @property
    def layout_json(self) -> str:
        return json.dumps(LAYOUT)

    def config_dict(self) -> dict:
        return {"backend": "mock", "controlled": sorted(self._controlled), **asdict(self.config)}


def _stack_outcomes(out: list[dict]) -> dict[str, np.ndarray]:
    keys = [
        ("episode", np.int64),
        ("seed", np.uint64),
        ("split_share", np.float64),
        ("on_time_share", np.float64),
        ("offered_value", np.float64),
        ("decisions", np.int64),
        ("fallbacks", np.int64),
        ("hard_violations", np.int64),
        ("digest", "U64"),
        ("abstentions", np.int64),
        ("finished_in_isolation", np.float64),
        ("duplicates", np.int64),
        ("reserve_crossings", np.int64),
        ("end_time_us", np.int64),
    ]
    res = {k: np.array([o[k] for o in out], dtype=dt) for k, dt in keys}
    dec = np.empty(len(out), dtype=object)
    for i, o in enumerate(out):
        dec[i] = o["decision_outcomes"]
    res["decision_outcomes"] = dec
    return res
