# Tonepath Algorithm Backlog

This backlog captures recommendation-quality issues that should be evaluated separately from memory/profile UX work. Do not use this file as a selector tuning checklist without first reproducing the issue with `eval diagnose`, `eval suite`, or real listening notes.

## Open Questions

- **Contextual feedback scope:** Skip now changes only the loaded path. With history on, saved skips can inform pending suggestions. Other feedback types still have per-track scoring effects. Review those separately before extending session-only semantics.
- **Intro vs full-track feel:** some tracks start brightly but settle into a calmer overall mood. Current features are mostly whole-track summaries and do not model intro/body changes.
- **Rhythm vs emotional color:** some songs have usable rhythm but feel gloomy or tense. Selector evidence needs better separation between movement, valence, tension, and darkness.
- **Sad to gently uplifting:** the path should lift gradually without jumping to loud, vocal-heavy, or dramatic tracks.
- **CLAP / hybrid promotion gate:** CLAP and hybrid remain evaluation-only until they show stable improvement over selector across emotion-transition scenarios.
- **Library coverage:** if a target mood has too few good candidates, selector tuning cannot create suitable music. Benchmark failures should distinguish library gaps from scoring mistakes.

## Evaluation Gates

- **Constraint parity:** selector, CLAP, and hybrid now all exclude current Disliked tracks. Keep exclusions and duplicate handling comparable before interpreting engine deltas.
- **Safety is not listening quality:** existing checks primarily test stored feature thresholds, metadata, and affect estimates. A passing suite does not independently prove that music feels warm, reassuring, or gently uplifting.
- **Semantic promotion:** compare the engines on the same eligible tracks and fixed prompts; report safety regressions separately from semantic relevance and phase transitions. Use listening labels to establish improvement before enabling an experimental mode.
- **Retrieval infrastructure:** cached embeddings and exact similarity scoring already support the current small library. Consider LanceDB only after measured retrieval latency/scale or a concrete Memory retrieval requirement; adding an index alone does not improve audio evidence or emotion judgments.

## Current Rule

Keep algorithm and model changes out of Phase 2 memory/profile implementation unless a failing validation run clearly points to selector tuning or weak model evidence.

Duration and arrival targets use whole songs. Verify the transition by ear, especially when too few tracks fit the time budget.

Remaining-queue rebuilds cannot increase the number of tracks or return to earlier phases. Replacement songs may have different lengths.
