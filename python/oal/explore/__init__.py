"""Exploratory headroom mapping. Outside protocol OAL-CPU-01.

Nothing in this package is registered: it changes no family, rule, scorer, corpus builder or
analysis of the pre-registered program, runs development parents only, and every number it
prints is simulated, development and exploratory. It asks one question: for which decision
family, if any, could an oracle beat the tuned rule R* by enough to justify training a model
(docs/headroom-map.md).

- :mod:`.bounds` is the shared arithmetic: per-parent oracle bounds, cross-fitted selection
  (choose on one half of the parents, score on the other), a small regression tree for the
  visible-cue bound, and paired-bootstrap intervals from :mod:`oal.stats`.
- :mod:`.rollout` is the whole-episode placement oracle (one step of lookahead with R*
  finishing the episode, at every focal decision).
- :mod:`.placement` is the development screen of deeper placement search (depth-2 lookahead
  planned natively on salt blocks, and a local cue model replayed closed-loop), with its fixed
  matrix, stop rule and cost projection (docs/placement-screen.md).
- :mod:`.tables` reads the development rows of Experiments A and B and maps rule selection by
  context and the lost-receipt response choice.
- :mod:`.judgment` reads rows of `oal-judgment`, from a pre-release build of the judgment family
  that is not in this repository, and maps the stale-advert trust decision of Experiment C.
- :mod:`.mission` reads the ledger of mission arms and states ceilings; it optimizes nothing.
"""

DEV_NAMESPACES = ("split_dev", "incident_dev", "judgment_dev", "mission_dev", "integration")
LABEL = "simulated, development, exploratory"
