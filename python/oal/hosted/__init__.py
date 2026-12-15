"""Hosted reference models (GPT-6 Luna, GPT-6.2 Sol, GPT-6.3 Astra).

These answer decision quality from the same local records as every other policy. They
are a hypothetical reference: hosted weights do not run onboard, no hosted energy is
known, and no hosted model is ever part of an onboard policy (docs/policy-comparison.md).

- :mod:`.request` builds one request per satellite record with the common schema.
- :mod:`.transport` sends it: :class:`MockTransport` for tests, :class:`OpenAITransport`
  only for an explicit live run with the key in the environment.
- :mod:`.cache` replays recorded responses keyed by (source, model, cache key); mock
  and live responses never share entries.
- :mod:`.budget` enforces a hard spend cap; :mod:`.config` holds the rates (rates.toml).
- :mod:`.client` runs one decision with retries and logging.
- :mod:`.policy` exposes a model as ``act(records)`` and adapts it to ``oal.train``.
- :mod:`.plan` preselects stratified scenario subsets.
"""

from .budget import SpendCapExceeded, SpendLedger
from .cache import CacheMiss, ResponseCache
from .client import Decision, HostedClient, HostedRunLog
from .config import DEFAULT_CONFIG, HostedConfig, ModelRate, Usage, load_config
from .plan import load_subset, save_subset, stratified_subset
from .policy import FALLBACK_REASONS, HostedPolicy, RecordsFromEnv
from .request import (
    ACTION_SCHEMA,
    INSTRUCTIONS,
    RecordError,
    build_record_request,
    build_request,
    cache_key,
    contract_record_text,
    menu_validity,
    parse_action,
    request_hash,
)
from .transport import (
    FatalTransportError,
    MockTransport,
    OpenAITransport,
    PermanentTransportError,
    TransientTransportError,
    normalize_response,
)

__all__ = [
    "ACTION_SCHEMA",
    "DEFAULT_CONFIG",
    "FALLBACK_REASONS",
    "INSTRUCTIONS",
    "CacheMiss",
    "Decision",
    "FatalTransportError",
    "HostedClient",
    "HostedConfig",
    "HostedPolicy",
    "HostedRunLog",
    "MockTransport",
    "ModelRate",
    "OpenAITransport",
    "PermanentTransportError",
    "RecordError",
    "RecordsFromEnv",
    "ResponseCache",
    "SpendCapExceeded",
    "SpendLedger",
    "TransientTransportError",
    "Usage",
    "build_record_request",
    "build_request",
    "cache_key",
    "contract_record_text",
    "load_config",
    "load_subset",
    "menu_validity",
    "normalize_response",
    "parse_action",
    "request_hash",
    "save_subset",
    "stratified_subset",
]
