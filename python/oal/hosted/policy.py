"""A hosted model as a policy object for the common evaluation loop.

The evaluation function in :mod:`oal.train` passes the canonical record JSON strings of
the current batch (``BatchEnv.records_json()``) and expects one menu index or -1 per
row. Each row becomes its own request containing only that satellite's record, so rows
never see each other. Results come back in row order whatever the concurrency.

Decision delay is not modeled here. The engine pauses the experiment clock while the
host computes and then applies the manifest's common delay, as for every other policy.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .client import Decision, HostedClient


class HostedPolicy:
    """``act(records) -> int16 array`` of menu indices or -1, one per record."""

    hosted = True

    def __init__(
        self, client: HostedClient, *, max_workers: int = 1, name: str | None = None
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self.client = client
        self.max_workers = max_workers
        self.name = name or f"{client.model}@{client.effort}"
        self.last_decisions: list[Decision] = []

    def act(self, records: Sequence[str]) -> np.ndarray:
        records = list(records)
        if self.max_workers == 1 or len(records) <= 1:
            decisions = [self.client.decide(r) for r in records]
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = [pool.submit(self.client.decide, r) for r in records]
                try:
                    decisions = [f.result() for f in futures]
                except BaseException:
                    for f in futures:
                        f.cancel()
                    raise
        self.last_decisions = decisions
        return np.array([d.action for d in decisions], dtype=np.int16)

    __call__ = act


# Reasons that mean the hosted policy failed to produce a usable choice, as opposed to a
# deliberate abstention. Reported to the evaluation loop as policy-side fallbacks.
FALLBACK_REASONS = frozenset(
    {"unparseable", "schema", "invalid_choice", "incomplete", "refusal", "transport_failure"}
)


class RecordsFromEnv:
    """Run a records-based policy inside ``oal.train.evaluate``.

    ``evaluate`` hands the policy a :class:`~oal.env.DecisionBatch`, while a hosted model
    needs each row's canonical record text from ``env.records_json()``. Wrap the
    environment factory with :meth:`wrap_factory`; the adapter then reads records from
    whichever environment produced the current batch.

        adapter = RecordsFromEnv(HostedPolicy(client))
        rows = evaluate(adapter, adapter.wrap_factory(env_factory(...)), seeds)
    """

    def __init__(self, policy: HostedPolicy) -> None:
        self.policy = policy
        self.name = policy.name
        self._env = None

    def wrap_factory(self, factory):
        def make(num_episodes: int):
            return _TrackingEnv(factory(num_episodes), self)

        return make

    def _records(self, batch) -> list[str]:
        if self._env is None:
            raise RuntimeError("no environment has produced a batch; use wrap_factory")
        records = self._env.records_json()
        if len(records) != len(batch):
            raise ValueError(f"{len(records)} records for a batch of {len(batch)} rows")
        return records

    def act(self, batch) -> np.ndarray:
        return self.policy.act(self._records(batch))

    def act_with_info(self, batch) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        choices = self.act(batch)
        fallback = np.array(
            [d.reason in FALLBACK_REASONS for d in self.policy.last_decisions], dtype=bool
        )
        return choices, {"policy_fallback": fallback}


class _TrackingEnv:
    """Delegates to an environment and marks it active whenever it produces a batch."""

    def __init__(self, env, owner: RecordsFromEnv) -> None:
        self._inner = env
        self._owner = owner

    def reset(self, *args, **kwargs):
        self._owner._env = self._inner
        return self._inner.reset(*args, **kwargs)

    def step(self, *args, **kwargs):
        self._owner._env = self._inner
        return self._inner.step(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)
