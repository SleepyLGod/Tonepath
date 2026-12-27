# Tonepath Algorithm Backlog

Use these questions to investigate a listening problem before tuning the selector. The observations below come from one local library, not a benchmark target for other listeners.

## Next Checks

1. **E1. Warning noise.** The explanation layer can turn a small scoring penalty into the same intensity warning as a clear mismatch. Compare Up Next, Why and `explain current` against the scoring notes. Keep genuine conflicts and missing evidence visible. An explanation-only fix must preserve queue order and scores.
2. **E2. Recognized but ineffective constraints.** Compare the two requests below. The second adds `gentle_uplift`, but the local planner builds the same calm phases and the gentle-lift adjustment only applies to a low-energy `lift` phase. Check whether available mood evidence can distinguish calmer choices without changing the destination to uplift. A different queue is not required if the same tracks still fit best.
3. **E3. Repeated openings.** Count distinct openers and overlap across requests. Check how many suitable alternatives exist. Compare with and without preferences, then isolate Likes from rules if the difference matters. Repetition in a small library is not by itself evidence of listener fatigue.

```bash
uv run tonepath eval path "我很焦虑，想二十分钟后平静下来" --json
uv run tonepath eval path "我很焦虑，想二十分钟后平静下来，不要压抑" --json
uv run tonepath eval path --suite --compare-preferences --json
```

## Open Questions

- **Intro vs full-track feel:** some tracks start brightly but settle into a calmer overall mood. Current features are mostly whole-track summaries and do not model intro/body changes.
- **Rhythm vs emotional color:** some songs have usable rhythm but feel gloomy or tense. Selector evidence needs better separation between movement, valence, tension, and darkness.
- **Sad to gently uplifting:** the path should lift gradually without jumping to loud, vocal-heavy, or dramatic tracks.
- **CLAP / hybrid promotion gate:** CLAP and hybrid remain evaluation-only until they show stable improvement over selector across emotion-transition scenarios.
- **Library coverage:** if a target mood has too few good candidates, selector tuning cannot create suitable music. Benchmark failures should distinguish library gaps from scoring mistakes.

## Evaluation Gates

- **Request fit before preferences:** use `eval path --suite --compare-preferences` to inspect actual changes in timing, phases and risks, keeping Dislikes excluded. Check the affected tracks by ear; a change in warning count alone is not a listening result.
- **Feedback scope:** Skip, too-loud, too-slow, and no-vocals may adjust the loaded path, never the next Request's scores. Keep saved events available for suggestions. Only explicit reactions and applied rules carry over as preferences.
- **Constraint parity:** selector, CLAP, and hybrid now all exclude current Disliked tracks. Keep exclusions and duplicate handling comparable before interpreting engine deltas.
- **Safety is not listening quality:** existing checks primarily test stored feature thresholds, metadata, and affect estimates. A passing suite does not independently prove that music feels warm, reassuring, or gently uplifting.
- **Semantic promotion:** compare the engines on the same eligible tracks and fixed prompts; report safety regressions separately from semantic relevance and phase transitions. Use listening labels to establish improvement before enabling an experimental mode.
- **Retrieval infrastructure:** cached embeddings and exact similarity scoring already support the current small library. Consider LanceDB only after measured retrieval latency/scale or a concrete Memory retrieval requirement; adding an index alone does not improve audio evidence or emotion judgments.

## Current Rule

Keep explanation changes separate from ranking and model changes. Compare the same library, preferences and requests before and after each change.

Duration and arrival targets use whole songs. Use `eval path --suite` to spot skipped phases and timing differences, then verify the transition by ear. A queue can meet its total duration and still skip the middle phase.

Remaining-queue rebuilds cannot increase the number of tracks or return to earlier phases. Replacement songs may have different lengths.
