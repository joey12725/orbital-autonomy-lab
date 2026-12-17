# After the run: a supplement to the deviation log

[Orbital Autonomy Lab](../README.md) · [Results](results.md) · [Protocol](preregistration.md) · [Decisions before the freeze](amendments-before-freeze.md)

This page records what was found after the registered run of 17 December 2026. The 186 entries made before the freeze stay as they were, in the [decision records](preregistration.md#12-deviation-log) the freeze binds by hash. The entries below were written with the results known. They change no result: no experiment was repeated, and no number, threshold or verdict of the run was altered.

## Deviation log · entries 187 onward, after the run

| # | Section | Registered → what happened and what is said about it | Effect on claims | Class |
|---|---|---|---|---|
| 187 | §§1,7,8,11 | Resource constraint. @@THREADS@@ | The resource constraint was breached. The determinism evidence supports keeping F’s outputs. No claim of compliance with the ceiling is made for F. | D · After · 2026-12-17 |
| 188 | §3 | Feasibility of the primary hypothesis. The registered incident distribution and recovery rules made B’s primary hypothesis effectively unattainable. Even with no added communication gap, the prescribed mix of lost inputs, delayed replies and forecast errors gives expected success of roughly one third for trust, two thirds for ordinary querying and eight ninths for deadline-aware querying. The registered simultaneous confidence rule requires at least 627 successes in 640 episodes to demonstrate 95% reliability. A policy that fails at zero has no demonstrated range. The same design was used in development. Its consequence for the primary hypothesis was recognized only after evaluation. The registered verdict “Hypothesis not observed”, every episode, the original thresholds and the range rule are kept. No experiment was repeated. A redesigned test requires a new registration and fresh evaluation parents. | The observed success counts, failure causes, duplicate effort and demonstrated ranges remain reportable. The primary result provides little evidence about whether deadline-aware recovery can outperform the alternatives under a design where the target is attainable. | D · After · 2026-12-17 |

## The report after the run

The run wrote its own report with the frozen code. That file is kept unchanged with the run's records; its SHA-256 is `b891b31132e96d2f95615cf3b50c5e87446788aff814171ee6892c3eec29fc9b`. The report published here was built from the same run files by a later commit. It opens with a list of everything that changed. The changes are wording, notes and labels: every estimate, interval, count, figure value and verdict is the same, and a check compares them.
