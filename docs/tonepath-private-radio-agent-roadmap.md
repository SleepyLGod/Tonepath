# Tonepath Private Radio Agent Roadmap

## Product Thesis

Tonepath is a local-first private radio agent for state-transition listening.

The product should help a listener move from a current state to a target state through an explainable path of local music. It should learn from local listening behavior, explicit feedback, optional LLM reflection, and optional private memory. Tonepath is not a Spotify clone, a music generator, a therapy product, or a generic AI DJ.

The core loop is:

```text
local library -> audio evidence -> request or memory -> path selection -> playback -> feedback -> profile -> better future paths
```

## Current State

Tonepath currently has a working local-first CLI/TUI prototype:

- local TOML config and workspace-local runtime/data paths;
- local library scanning, pruning, dirty metadata reporting, and failed-analysis reporting;
- local audio feature analysis for duration, format, loudness, energy, BPM, vocalness, and tagging where available;
- deterministic bilingual intent parsing for Chinese and English prompts;
- bilingual duration and arrival targets, whole-track path planning, and selector scoring with explainable reasons;
- controlled `mpv` playback with local JSON IPC, real pause/resume, seek, volume, progress, and process cleanup;
- saved-session queue snapshots, bookmarks, exact local replay, and JSON/M3U8 export;
- five-category local privacy inventory, sanitized personal-data export, and preview-before-delete CLI controls;
- Textual TUI with first-run Setup, prompt intake, timeline, queue, now-playing state, why panel, private Memory, Listening History, Data & Privacy, and event log;
- visible, reversible track Like/Dislike reactions plus contextual skip, no-vocals, too-loud, and too-slow feedback;
- profile comparison plus deterministic and LLM/Codex-assisted pending suggestions, explicit dismissal, and single-rule removal;
- benchmark/eval commands for intent, selection, suite checks, diagnostics, CLAP/hybrid bake-off, audit packs, Codex audit, and rerank preview;
- optional DeepSeek/Qwen prompt parsing and packaged Codex audit skill;
- GitHub CI and packaged resource checks.

This is enough to prove the product direction. Profile and Memory loops now exist; Saved Sessions, Listening History, and Player Core are also implemented. The personalized radio experience still needs real listening evidence before it can be called mature.

### Progress Boundaries

| Area | Implemented | Remaining acceptance |
| --- | --- | --- |
| Player and TUI | Real mpv controls, background Request/Memory work, themes, keyboard workflow guards | Real listening comfort and terminal-specific usability |
| Memory and Profile | Separate capture/consolidation, pending suggestions, explicit apply/dismiss, single-rule removal | Whether summaries and applied preferences remain useful over time |
| History | Queue snapshots, CLI export/bookmarks, TUI exact replay and legacy Request rerun | User comprehension of replay versus new selection |
| Privacy and Setup | CLI/TUI controls, explicit consent and deletion previews, guided preparation | User comprehension of data boundaries and model permissions |
| Reactions | Fixed Like bonus, reversible Dislike, preview/restore | Like versus phase fit; contextual Skip semantics |
| Semantic ranking | CLAP/hybrid evaluation with the same Dislike exclusions as the selector | Fair quality comparison and a measured promotion gate; not enabled in normal listening |

Implementation and regression coverage are not evidence that a path sounds right. Keep engineering checks, terminal smoke, and actual listening results separate; do not mark quality acceptance complete solely because `eval diagnose` reports no failures.

Saved-session commands are available now:

```bash
uv run tonepath history list
uv run tonepath history replay <session-id>
uv run tonepath history export <session-id> --output <directory>
```

## Product Gaps

### Listening and Feedback

- Stable Like/Dislike is visible in Now and Queue, and Disliked tracks can be previewed and restored; real-user comprehension still needs validation.
- TUI feedback shows which queue positions changed, with before/after titles in Events. It does not attribute a replacement to a particular scoring factor or claim it sounds better.
- Why and `explain current` separate phase fit, preferences used at selection and audio evidence. Saved rule reasons do not indicate the direction of the score change or prove that a preference decided the pick.
- TUI Suggestions now offer Apply/Dismiss, and Memory Profile includes removable active preferences. Their usefulness and readability still need user acceptance.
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
- **Advisory before mutation.** LLM and Codex outputs should create pending suggestions first. Applying profile rules should be explicit or governed by a clear local policy.
- **Clean boundaries.** Analysis extracts facts. Planning parses intent. Selection scores candidates. Profile summarizes user preference. LLM reflects over safe evidence. TUI displays and captures input.
- **Privacy is a product surface.** Privacy status should be inspectable and understandable by normal users.

## Near-Term Roadmap

### Phase 1: Profile Learning and Feedback Visibility

Goal: turn feedback into visible, inspectable, and useful user preference.

Key work:

- Generate deterministic profile suggestions from local feedback.
- Generate optional LLM/Codex profile suggestions from privacy-safe evidence packs.
- Require explicit apply before suggestions affect selection.
- Make `profile inspect` show active rules, pending suggestions, source, confidence, and rationale.
- Let selector apply profile rules with clear candidate reasons.
- Add `eval selection --with-profile` and `eval selection --no-profile` to compare behavior.
- Show in TUI when feedback changed the upcoming queue or profile suggestions.

Acceptance:

- Saved `too-loud` feedback in focus sessions can suggest a preference for quieter focus music.
- A Like gives that track a fixed bonus. Likes on low-vocal tracks can also suggest a broader low-vocal preference.
- A saved Skip on a high-BPM focus track can suggest reducing fast tracks in focus sessions. Only applying the suggestion creates that preference.
- Candidate explanations clearly show profile rule effects.
- LLM/Codex suggestions never upload audio, local paths, API keys, or full library dumps.
- A user can give feedback, inspect what Tonepath learned, apply or delete a rule, and compare selection with and without profile influence.

### Phase 2: Private Memory and Tree-Hole Workflow

Goal: let users express mood and context naturally, without manually tuning preferences.

Memory is a private listening-context surface, not therapy, medical advice, or mental health treatment. It should help Tonepath understand listening intent and constraints without making clinical claims. It is separate from the ad-hoc Request box: Request makes a path now; Memory stores longer-running context for profile consolidation.

Implemented commands:

```bash
uv run tonepath memory add "最近写代码很烦，听到人声会更乱"
uv run tonepath memory add --stdin
uv run tonepath memory show
uv run tonepath memory edit
uv run tonepath memory consolidate --llm --confirm
uv run tonepath memory suggest --llm --confirm
```

Product behavior:

- Append private memory entries to a local machine-readable log.
- Consolidate the log into a human-readable, editable `memory/profile.md`.
- Use LLM reflection only with explicit opt-in or local privacy policy.
- Feed memory-derived insights into pending profile suggestions, not directly into selector mutation.
- Avoid therapy or medical claims.

Example user entry:

```text
Today my mind is noisy. I do not want vocals. I need a little rhythm, but nothing sharp, so I can write for one hour.
```

Possible derived signal:

- source state: irritated or overloaded;
- target state: focus;
- constraints: avoid vocals, low stimulation;
- preference hypothesis: soft rhythm, low loudness, low vocalness.

Acceptance:

- Memory logs are stored locally and deletable.
- Reflection output is structured and source-grounded.
- Memory text is never sent to LLM without explicit consent.
- TUI shows memory-derived profile suggestions without turning them into therapy advice; their real-user usefulness remains to be validated.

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
- Playback and TUI never trigger model analysis in real time.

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
- Add small no-profile versus deterministic-profile versus LLM/Codex-profile checks.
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
- `analysis.py`: extract audio facts and model-derived features.
- `planner.py`: parse intent and build state-transition phases.
- `selector.py`: score candidates from audio and metadata evidence, explicit track reactions, and applied profile rules.
- `profile.py`: build profile evidence, generate suggestions, and apply profile rules.
- `memory.py`: append private memory logs, consolidate them into Markdown, and generate profile suggestions.
- `llm.py`: provider configuration and strict request/response handling.
- `evaluation.py`: read-only audit, benchmark, and comparison flows.
- `tui.py`: display, input, and playback controls only.
- `db.py`: persistence only, not product logic.

If a module needs "and" to describe its responsibility, split it.

Engineering rules:

- Do not add abstractions before a second real use case exists.
- Do not let LLM response parsing become ad hoc string handling.
- Do not add model dependencies to the default install path.
- Do not let TUI hide long-running work.
- Do not let profile learning silently rewrite user state.
- Keep privacy tests near every new evidence pack.

## Immediate Next Step

The visible reaction layer is now implemented: Like and Dislike are reversible current states, Dislike hides a track from future Requests, Skip remains contextual, and the TUI can preview and restore hidden tracks without rewriting the loaded path.

Single-rule removal and pending-suggestion dismissal now provide a small preference-control surface without a larger Taste/Profile dashboard. These controls preserve Memory, reactions, feedback, history, and the loaded path; changes are used by the next Request.

Skip, too-loud, too-slow, and no-vocals adjust only the loaded path. With history enabled, saved feedback can inform pending suggestions but does not directly penalize tracks in future Requests. Rebuilding keeps the remaining phase slots instead of repeating the full plan. CLAP/hybrid respect Dislike exclusions, but still require measured quality improvement before promotion.

Use `eval path --suite` to check whole-song queues before listening. Unlike the fixed-size candidate benchmark, it shows when the destination phase starts for arrival requests, actual queue length, skipped phases and risks beyond the first three tracks. Use `eval path "<request>" --json` to review the exact order and preference evidence.

Real listening validation remains open: confirm that fixed Like bonuses help without dominating phase fit, that Dislike recovery is understandable, and that Skip remains meaningfully different from Dislike. A larger dashboard or new retrieval database should follow a demonstrated gap, not just feature availability.
