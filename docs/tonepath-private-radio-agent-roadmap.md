# Tonepath Private Radio Agent Roadmap

## Product Thesis

Tonepath is a local-first private radio agent for state-transition listening.

The product should help a listener move from a current state to a target state through an explainable path of local music. It should learn from local listening behavior, explicit feedback, optional LLM reflection, and optional private memory. Tonepath is not a Spotify clone, a music generator, a therapy product, or a generic AI DJ.

A Request builds a path now. Memory is optional context for future suggestions, not another way to start playback.

```text
Request + local audio evidence + current preferences -> path -> playback
Skip / quieter / more energy / no vocals in the player -> adjust the remaining path
Like / Dislike -> update the track preference for future Requests
Saved feedback or Memory -> suggestion -> explicit apply -> future Requests
```

## Current State

Tonepath is a working local-first CLI and terminal player. Profile and Memory loops now exist. The engineering milestones below describe shipped behavior, not a verdict on how the music sounds.

| Milestone | What works today | What still needs checking |
| --- | --- | --- |
| A. Library and playback | Saved music folders stay consistent across launch directories. Replaced files need fresh analysis. CLI explanations and feedback follow the playing track in a saved session. | Check older relative folders against their [resolved locations](user-guide.md#config). |
| B. Player | Path shows planned phase times, Now follows mpv, and Up Next shows the remaining tracks. The full Why panel is available even on narrow terminals. | Whether listeners understand the difference between a conflict (`!`) and uncertain vocals (`?`). |
| C. Feedback and preferences | Events show queue changes. Why separates audio evidence from preferences at selection. Memory notes, suggestions and active rules have distinct controls. | Whether people understand Skip versus Dislike and find applied rules helpful over time. |
| D. Complete paths | Planning and History load wait for Space. Continue Path plays through once by default. Natural completion and a final Skip have different endings; Space replays the loaded queue in either case. | Whether the transitions and ending feel right during uninterrupted listening. |

Guided Setup, local data controls and Listening History are available in both interfaces. With history enabled, a saved queue can be replayed in its original order, omitting unavailable files. Rerunning a Request makes a **new** selection. Older sessions without a snapshot support only the latter.

```bash
uv run tonepath history list
uv run tonepath history replay <session-id>
uv run tonepath history export <session-id> --output <directory>
```

See the [User Guide](user-guide.md) for commands, controls and privacy boundaries. Automated tests and terminal checks verify behavior; they do not establish listening quality.

## Product Gaps

### Listening and Feedback

- Events can show which songs changed, not whether a replacement sounds better.
- Saved rule reasons do not indicate the direction of the score change or prove that a preference decided the pick.
- More elaborate preference dashboards should follow an observed gap, not replace the lightweight review flow prematurely.

### Recommendation Quality

- Selection quality still depends on whether the local library contains suitable music.
- Audio model output, especially vocalness and tags, is useful but not absolute.
- Selector weights need ongoing calibration against real prompts and local libraries.
- Long-term feedback is still underused.
- Transition smoothness between phases is not yet modeled deeply.

### Models and Music Understanding

- CLAP and hybrid bake-off tooling exists, but neither has earned promotion into default listening.
- Essentia-TF is the main local tagging route, but the quality boundary needs clearer product validation.
- `audio-separator` and Demucs-style separation are useful fallback tools, not primary music-understanding models.
- Future candidates such as YAMNet, MERT, Music2Vec, MuQ/MuLan-style embeddings, or other local music models should be evaluated only after the current profile loop is stable.

### Codex and LLM

- Codex audit is advisory; it does not yet become a controlled recommendation improvement loop.
- Codex and LLM can generate pending profile suggestions, but their long-term usefulness still needs real-user validation.
- LLM outputs need strict schemas, validation, and evaluation before they can safely affect profile rules.

### Privacy and Trust

- Privacy boundaries are visible in CLI and TUI inventory, export, deletion previews, and docs; real-user comprehension still needs validation.
- LLM profile evidence packs need continuous privacy tests.
- Users should see what can leave the machine, what stays local, and what evidence supports each suggestion.

## Design Principles

- **Local-first by default.** Audio files, library state, profile rules, memory logs, and playback history stay local unless the user explicitly opts in.
- **LLM is reflective, not factual.** LLMs may summarize preferences, parse language, rewrite explanations, and suggest profile rules. They must not invent BPM, vocalness, genre, mood, lyrics, or track facts.
- **Evidence before recommendation.** Every recommendation should be traceable to prompt intent, stored audio evidence, feedback, profile rules, or clearly labeled audit context.
- **User effort is optional.** A basic user should only need `prepare`, `status`, and `tonepath`. Advanced users can configure models, run audits, inspect profile rules, or add private memory notes.
- **No hidden heavy jobs.** TUI must not silently download models, run source separation, or call online services.
- **Advisory before mutation.** LLM and Codex outputs should create pending suggestions first. Only the listener can apply a rule.
- **Clean boundaries.** Analysis extracts facts. Planning parses intent. Selection scores candidates. Profile summarizes user preference. LLM reflects over safe evidence. TUI displays and captures input.
- **Privacy is a product surface.** Privacy status should be inspectable and understandable by normal users.

## Product Roadmap

### Phase 1: Profile Learning and Feedback Visibility

Implemented. The player can adjust the loaded path without creating a lasting rule. With history enabled, saved feedback can also support suggestions. A Like favors close matches; Dislike hides a track from new selections until cleared.

- Review local or opt-in AI suggestions with `profile inspect`. Apply or dismiss each suggestion explicitly. Active rules can be removed individually.
- Compare a real queue with and without Likes and rules using `eval path --compare-preferences`. Both versions respect Dislikes.
- Validate by ear whether a rule helps in the intended situation without overriding a different request.

### Phase 2: Private Memory

Implemented. Save a note locally, optionally summarize it into an editable `memory/profile.md`, then request suggestions. Neither writing the note nor editing the Markdown directly changes recommendations. The TUI can review existing suggestions without calling AI.

```bash
uv run tonepath memory add "最近写代码很烦，听到人声会更乱"
uv run tonepath memory show
# Optional external processing, with consent and a configured provider:
uv run tonepath memory consolidate --llm --confirm
uv run tonepath memory suggest --llm --confirm
```

Check whether a listener can trace each suggestion back to evidence and decline it without losing the note. See [Private Memory](user-guide.md#private-memory-and-tree-hole-notes) for the full workflow.

### Phase 3: Music Understanding and Model Quality

Goal: improve audio evidence quality without turning Tonepath into a model zoo.

Key work:

- Keep Essentia-TF as the current primary local tagging route.
- Treat source separation as slow fallback evidence.
- Build a small model bake-off only when benchmark or real usage shows a concrete weakness.
- Compare models on vocal/instrumental, low stimulation, mood/theme, instrument, and focus suitability.
- Keep all heavy models optional and workspace-local.

Model candidates to evaluate later:

- Essentia music extractors and TensorFlow models;
- YAMNet for broad audio event tags;
- MERT or Music2Vec-style music representation models;
- MuQ/MuLan-style text-music embedding models;
- source separation tools only for vocal stem evidence.

Acceptance:

- New model routes must improve at least one measured failure mode.
- Do not add a new model route without a benchmarked failure mode and measured improvement.
- Every model field stores source and confidence.
- Selector never treats model predictions as absolute truth.
- Playback never triggers model analysis. Preparing a library is a separate user action.

### Phase 4: Product Shells and Integrations

Goal: add broader surfaces only after the core private-radio loop is stable.

Future features:

- Spotify playlist or URI handoff, not Tonepath-controlled Spotify playback.
- macOS app shell over the same local core.
- Web remote for local playback control.
- Broader saved-session workflows beyond the implemented CLI and TUI history navigation.
- Authorized catalog or playlist handoff beyond the implemented local M3U8 session export.
- Calendar or task context, if privacy boundaries are clear.
- LLM narrator or session reflection, if it only rewrites stored evidence.

Not now:

- Spotify, Kugou, NetEase, or platform scraping.
- AI music generation.
- Public radio or webcasting.
- Large app shell before the core loop is stable.
- Default online search for every song.

## Benchmark Strategy

Benchmarking should be useful, not performative.

Short term:

- Keep intent parser fixtures for Chinese and English.
- Keep selection suite scenarios for core states such as focus, calm, sleep, energize, and low stimulation.
- Run `eval path --suite` to check complete queues, skipped phases and timing. Add `--compare-preferences` to isolate the combined effect of Likes and rules.
- Use top-k red/yellow flags to catch obvious bad recommendations.
- Use Codex/web audit as optional spot review, not a mandatory test dependency.

Not now:

- Cross-user benchmark.
- Public leaderboard.
- Large-scale recommender metrics.
- Training-like evaluation loops.

Profile benchmark should stay lightweight:

- Seed a small local feedback pattern.
- Confirm selector movement is in the expected direction.
- Confirm explanations cite profile rules.
- Confirm deleting profile data removes the personalization effect.
- Confirm LLM/Codex-suggested profile rules improve or explain a concrete selection change before treating them as useful.

## LLM Strategy

LLM should participate in:

- natural-language intent parsing;
- memory consolidation;
- profile preference summarization;
- profile rule suggestion;
- explanation rewriting;
- Codex audit and rerank review;
- wording of user-facing insights.

LLM should not:

- infer audio facts;
- inspect audio files;
- receive absolute local paths;
- receive API keys or secrets;
- receive full library dumps by default;
- directly mutate SQLite state;
- become the selector's hidden ranking engine.

The safe pattern is:

```text
local evidence pack -> LLM/Codex suggestion -> validation -> pending suggestion -> explicit apply -> selector reason
```

## Engineering Boundaries

Keep modules simple and bounded:

- `scanner.py`: discover local tracks and read metadata.
- `analysis.py`: select tracks for offline analysis, merge measurements and store evidence.
- `audio.py`: decode local audio, estimate signal features and run optional stem separation.
- `planner.py`: parse intent and build state-transition phases.
- `selector.py`: score candidates from audio and metadata evidence, explicit track reactions, and applied profile rules.
- `profile.py`: build profile evidence, generate suggestions, and apply profile rules.
- `memory.py`: append private memory logs, consolidate them into Markdown, and generate profile suggestions.
- `llm.py`: provider configuration and strict request/response handling.
- `evaluation.py` and `path_evaluation.py`: candidate checks, audit evidence and whole-path comparisons.
- `tui.py`: player display, input, playback controls and background task coordination.
- `db.py`: persistence only, not product logic.

Engineering rules:

- Do not add abstractions before a second real use case exists.
- Do not let LLM response parsing become ad hoc string handling.
- Do not add model dependencies to the default install path.
- Do not let TUI hide long-running work.
- Do not let profile learning silently rewrite user state.
- Keep privacy tests near every new evidence pack.

## Recommendation Trust and Path Quality

**Phase E: Recommendation trust**

1. **E1 complete: Explain trade-offs accurately.** Up Next, Why and `explain current` distinguish ordinary adjustments, uncertain vocals and request conflicts without changing scores or order.
2. **E2 complete: Check explicit constraints.** `eval path --compare-request` separates parsed constraints, scoring changes and queue changes on the same local library.
3. **E3 complete: Honor explicit constraints.** “不要压抑” lowers scores for darker mood estimates without changing the destination. Smart parsing keeps locally recognized constraints when the provider omits them.
4. **E4 complete: Measure repetition.** `eval repetition` separates repeated openers from queue overlap and compares nearby alternatives with Likes and rules switched independently. No ranking change.

**Phase F: Path quality**

1. **F1 complete: Calibrate Likes.** A Like can tip a close score without overriding a full point of stage fit. Existing saved paths keep their original order and explanations.
2. **F2 complete: Preserve short transitions.** Keep the opening and total duration. Use an already selected song for a missed middle stage only when it fits and leaves time for the destination.

**Phase G: Feedback effectiveness**

1. **G1 complete: Measure adjustments.** `eval feedback` compares the next song, next three and remaining queue after one player adjustment. Check direction, new conflicts and timing independently.
2. **G2.1 complete: Keep the original safeguards.** Asking for more energy changes the fit target without relaxing the original phase's conflict checks. Later no-vocals feedback still applies.
3. **G2.2 complete: Protect the next song at internal handoffs.** Don't replace a better fit against the feedback direction just to hit an intermediate timestamp.
4. **G3 complete: Recover time lost to shorter replacements.** Add suitable whole songs only when an adjustment leaves a larger shortfall. Preserve the landing song for arrival requests. Check remaining duration errors separately from listening quality.

**Phase H: Maintenance.** Consolidated shared helpers and evaluation fixtures, refreshed the player guide, stabilized saved music folders across launch directories and guarded playback updates during TUI shutdown.

**Phase I: Recording identity.** Exact copies respect Dislikes. Verified moves and tag edits preserve recording identity; a confirmed replacement does not inherit the old recording's preferences or manual metadata. Loaded queues and History check recording identity. New saved sessions retain Request semantics for replay.

**Phase J: Availability.** An incomplete scan no longer prunes missing entries. Prepared music remains playable while other files await analysis. A failed Request preserves the current path. New selections and continuous TUI playback bypass unavailable files without treating them as negative feedback.

**K0: Comparable evaluations.** Selector, CLAP and hybrid start with the same eligible files. Check CLAP cache coverage before interpreting differences. Incomplete coverage is not a ranking verdict; no eligible music is a library issue. See the [evaluation guide](user-guide.md#evaluation-and-audit).

**Phase K: Audio evidence.** Local section summaries, sustained loudness checks and vocal listening reviews help identify passages worth checking. They do not automatically change rankings.

**Phase L: Request understanding.** Paired local and simulated Smart checks cover negation, partial replies, timing and secondary preferences. Duration and arrival have different whole-song targets.

**M1: Starting point versus destination.** The local planner distinguishes explicit current-state descriptions from requested goals. Whether the starting state should change the opening music is still an open question.

**M3.1: Ordered goals.** For “relax first, then focus”, the local parser selects focus as the destination. Explicit intermediate steps do not yet control the music or timing of individual phases.

**M3.2: Maintaining a state.** “I'm focused, keep me there” now targets focus. The state must be clear in the same request. This does not reuse an earlier session or skip the usual transition.

Use the [algorithm backlog](tonepath-algorithm-backlog.md) for reproduction steps and evaluation criteria. Real listening is still needed to judge transitions, preference strength and whether repeated openings become tiring.
