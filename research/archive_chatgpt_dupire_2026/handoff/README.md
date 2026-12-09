# LocalVolatility — Nicolas-facing forward-density work handoff

## Goal

Produce a small, clear set of figures that directly answers Nicolas’s questions and advances the paper story.

The figures must be understandable at a glance. They are not diagnostic dashboards.

## Final outputs

1. NN density versus finite differences on real DAX quotes.
2. Synthetic geometric-Brownian-motion check.
3. Market-implied density versus a matched lognormal density.
4. Density from the price network versus density from the volatility network.
5. Option-implied density versus Nicolas’s subsequent 316-day realised DAX series.
6. A compact table comparing the three mean identities Nicolas requested.

## Core rule

No retraining unless separately authorized.

Use existing frozen models, caches, quotes and realised-data files. Do not replace a missing requested result with a different experiment without stating the substitution.

## Contents

- `implementation_prompt.md` — complete instructions for the implementation agent.
- `figure_brief.md` — exact purpose and design of every figure.
- `scientific_constraints.md` — mathematical and interpretive requirements.
- `source_map.md` — known sources and external dependencies.
- `acceptance_tests.md` — checks required before delivery.
- `decision_log.md` — decisions already made in this chat.

The implementation agent should read all files before changing code.
