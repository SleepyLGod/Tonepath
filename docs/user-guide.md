# Tonepath User Guide

This guide covers daily usage, advanced analysis, evaluation, profile learning, privacy, and local runtime configuration. The short project overview stays in the main [README](../README.md).

## Normal Workflow

The normal user flow is:

```text
setup -> prepare -> status -> listen or tonepath
```

Start from a project-local environment:

```bash
uv sync --extra mir
uv run tonepath setup
# Skip this step if Setup already prepared the library.
uv run tonepath prepare
uv run tonepath status
uv run tonepath listen "我现在很烦，想写论文，低刺激，不要人声" --dry-run
```

`prepare` uses Essentia for local audio analysis, even with `--fast`. The `mir` extra installs it. This is separate from downloading optional tagging models. You don't need a `.env` file for Private mode.

On first use, `tonepath setup` asks only three things:

1. **Music**: choose an existing local music directory.
2. **Experience**: choose `Private` or `Smart`; `Custom` exposes advanced choices.
3. **Review & Start**: read what stays local, confirm the config, then separately choose whether to prepare the library and whether to set up optional local models.

`Private` keeps listening Requests and Memory local by default. `Smart` asks separately for permission to parse new Requests with AI. Choosing Smart alone does not grant consent. `Custom` keeps Requests local even if you enable AI for manual Memory tasks. Setup checks for a key without asking for, printing or storing it.

Run `tonepath setup` again to see the current Music Library, Experience & AI, Local Models, Local Data, and Prepare Library settings. Choose only the section you want to change. Adding a music directory preserves the existing list; removing one is explicit.

For scripts and reproducible environments, presets remain available:

```bash
uv run tonepath setup --preset private --music-dir ~/Music
uv run tonepath setup --preset smart --music-dir ~/Music --send-to-llm --llm-provider deepseek
uv run tonepath setup --preset custom --llm-provider qwen --dry-run
```

`--preset smart` does not send text unless `--send-to-llm` is also present. Keys remain in environment variables or the local `.env`. An explicit CLI `--provider` takes precedence where supported. Otherwise `TONEPATH_LLM_PROVIDER` overrides the saved provider for this process. Setup shows the effective choice without saving the override. An invalid override or missing key keeps new Requests local; Tonepath does not silently try a different provider.

`tonepath prepare` scans configured music directories, prunes missing tracks, analyzes missing or changed features, and follows the configured model policy. The default `balanced` policy uses the workspace-local Essentia-TF runtime for vocalness/tagging when that runtime is ready. If the tagging runtime is missing, `prepare` prints the setup command and still leaves the local library usable.

If `scan` or `prepare` reports **Scan incomplete**, the index and your preferences are unchanged. Reconnect the drive or restore access to the reported path, then retry. A successful scan still removes entries for songs that are no longer in the scanned folders. A missing folder with no indexed songs can be skipped.

After upgrading, run `tonepath scan` before editing tags or reorganizing files to establish audio fingerprints. On subsequent scans, changing only tags or artwork keeps the recording's Like/Dislike and audio analysis. Replacing the recording at the same path clears its reaction and analysis and detaches old feedback. Re-encoding can count as a new recording. When audio fingerprints are unavailable, Tonepath falls back to the file fingerprint, so a tag edit may also reset the reaction.

After renaming or moving songs, run `tonepath scan` with both the old and new music folders configured and accessible. If one missing path matches one new file by audio fingerprint in the same scan, the song keeps its preferences, analysis and history. History shows the original title and plays from the new location. Copies have separate records. Tonepath won't transfer preferences when fingerprints are missing or the match is ambiguous.

**Unavailable files** are separate from pending analysis. New Requests and feedback adjustments leave out missing or unreadable files without removing their preferences or history. If a drive goes offline, reconnect it before scanning. Files that return at the same path are eligible again on the next Request without a rescan.

The TUI follows recognized moves in a loaded queue. `>`, `<`, Continue Path and Repeat Path bypass unavailable entries without recording a Skip or rewriting the queue. If playback runs out of accessible files, reconnect and press Space to retry. Manual and Repeat One won't automatically switch songs. A different recording at the same path still stops playback: scan and run a new Request. CLI `listen` and `start` check the playlist before handing it to mpv, not between songs.

`tonepath status` shows what's ready and what to do next. **Partially ready** means you can listen now. New Requests and feedback adjustments skip tracks missing tempo, loudness or energy. When the tagging runtime is ready and the configured mode isn't `fast`, each track also needs vocalness and tags. Run `uv run tonepath prepare` to include more songs. If a file keeps appearing under `Missing analysis files`, check that it can be decoded. You don't need to remove it to play the rest.

If recommendations look confusing because of bad tags, inspect the library hygiene report:

```bash
uv run tonepath library issues
uv run tonepath library issues --json
```

Local title and artist corrections follow a recording through tag edits and recognized moves. If a scan confirms different audio at the same path, it clears the old corrections. When either audio fingerprint is missing, Tonepath keeps the corrections; use `clear-meta` if the song changed.

Use local display overrides for bad metadata without editing audio files:

```bash
uv run tonepath library set-meta 42 --title "A Better Title" --artist "A Better Artist"
uv run tonepath library clear-meta 42
```

Overrides are stored in Tonepath's SQLite `track_enrichment` table as local metadata evidence. They affect display and the possible duplicates shown by library diagnostics, but do not modify scanned tags, model caches, or music files.

New paths and evaluations count matching audio fingerprints once, even if the files have different names or tags. Different fingerprints stay separate, so two performances of the same piece can both play. This is an exact match, not a similarity test: a re-encode may count separately. Entries without fingerprints fall back to title, artist and duration grouping. Run `uv run tonepath scan` to refresh an older index. Exact History replay keeps the saved order.

`tonepath listen "..."` checks readiness and previews or plays a local listening path. It uses local planning by default. Smart mode can use AI Assist to interpret your Request when configured. Like and Dislike are saved directly; suggested preferences only take effect after you apply them.

Run a short preparation pass for testing:

```bash
uv run tonepath prepare --limit 5
uv run tonepath prepare --fast
uv run tonepath prepare --full
uv run tonepath prepare --full --setup-models
uv run tonepath status
```

Removing a folder in Setup excludes its tracks from preparation, new Requests and evaluation. It doesn't delete files, analysis, Likes or history. The current queue stays loaded, and you can still replay saved paths. `status` counts excluded tracks separately under `Tracks outside music dirs`.

To index a folder once without changing Setup, use `scan`. Once configured, Tonepath only recommends tracks from your selected folders. To include another folder, add it in Setup and run `prepare`.

```bash
uv run tonepath scan /path/to/music
```

## TUI and Playback

On a new `TONEPATH_HOME`, the player opens **Getting Started** so you can choose Music, Experience, and Review & Start without learning the advanced config names. Once a config exists, setup no longer opens automatically. Press `c` outside Request or Memory input whenever you want to review or change one setup area.

Run `uv run tonepath` or `uv run tonepath tui`, type a listening goal, and press Enter to create a session. Passing a prompt to `tonepath tui "..."` creates the session immediately, but still does not autoplay. With playback history enabled, Tonepath records playback events locally in SQLite.

Press `/` to edit the Request or `n` to start a blank draft. Neither interrupts playback. If a new Request fails, your draft stays available and the current path keeps playing or stays paused. A successful Request stops the old track and loads the new queue at **Ready**. Press Space to play.

Setup saves configuration only after the review step. Preparing the library and downloading optional local models are separate confirmations. TUI preparation runs in the background: Help, themes, and playback remain responsive, and the current queue does not change. Newly scanned evidence is used by the next Request. Privacy deletion is unavailable until preparation finishes so the two tasks cannot rewrite the same local state concurrently.

The TUI has a small built-in theme pack: `Warmline`, `Midnight`, `High Contrast`, `Solarized Dark`, `Solarized Light`, `Catppuccin Mocha`, `Catppuccin Latte`, `Dracula`, and `Jukebox`. Press `t` to cycle themes; Tonepath stores the choice in `config.toml` under `[ui] theme = "..."`.

These palettes are fixed local Tonepath palettes inspired by mature terminal color systems such as Solarized, Catppuccin, Dracula, and black/green music-player TUIs. Tonepath does not download external theme files and does not require Ghostty, iTerm, oh-my-zsh, or any terminal theme to be installed. Fonts are controlled by your terminal app, not Tonepath. Use a readable monospace font in Ghostty, iTerm, Terminal, or your preferred terminal.

**Up Next** lists only the songs after the current one. If Now shows `03 / 07`, the list starts at `04`. Each song uses its phase color from the Path bar. `♥` and `×` mark likes and dislikes. `!` flags evidence of a conflict with your request. `?` means you asked to avoid vocals but the analysis couldn't rule them out. Ordinary trade-offs appear in Why without a warning.

**Why This Track** starts with the fit or trade-off for this stage. **Your Preferences** appears only when the saved score includes personal input. A Like raised the score; a rule may have raised or lowered it. Neither proves the song would have been left out otherwise. For example, if you undo a Like now, the heart in Now disappears but Why still shows the bonus used when the song was picked.

At 80×24, Up Next uses the full width. At any size, press `w` for every recorded preference, audio estimates and scoring notes, or `?` for all shortcuts. Use `PgUp`/`PgDn` to scroll and `Esc` to return. Press `e` to expand the latest event into a scrollable log.

**Path** shows the whole queue. Each phase is labeled with its planned start time from the first song. For example, `Focus 28:39` means the first focus track starts 28 minutes and 39 seconds into the queue. The diamond marks your position, not time spent listening. Skipping a song moves it forward. If track lengths are missing, the path uses track order and omits the timestamps.

**Now** shows just the current song. The dot follows its playback position, including when you seek. The clock, pause state and volume come from `mpv`. The small pulse beside the artist reflects estimated energy, not a live audio spectrum. Press `w` for the track's audio evidence.

TUI keys:

```text
/          focus prompt
n          new prompt
Enter      submit prompt when input is focused
space / p  play, pause, or resume
Left/Right seek backward/forward 10 seconds
Up/Down    raise/lower volume by 5%
x          stop playback
s          skip for now and adjust the remaining path
>          next track without feedback
<          previous track without feedback
l          like / clear Like; affects future Requests only
u          dislike / clear Dislike; hides the track from future Requests
h          browse and preview Disliked tracks outside text input
v          avoid vocals for the rest of this path
+          too loud; lower energy for upcoming tracks
-          too slow; raise energy for upcoming tracks
m          cycle playback mode
c          open Setup outside Request or Memory input
Ctrl+L     open listening history
d          open Data & Privacy outside Request or Memory input
Ctrl+O     open or hide the memory notes panel (Control + letter o, not zero)
Ctrl+S     save memory locally
Ctrl+Enter save memory and update profile with AI Assist
Ctrl+P     show the consolidated memory profile
Ctrl+G     view existing suggestions locally
g          generate with AI while the Suggestions table is focused
j / k      move through suggestions
Enter      apply selected suggestion when suggestions are focused
Tab        move to Apply, Dismiss, or Remove; Enter activates the button
t          cycle visual theme
i          show AI Assist status
e          expand/collapse event log
w          show full selection evidence
PgUp/PgDn  scroll the focused explanation, help or event log
Esc        leave Request editing or close the open panel
a          show Codex audit command
r          show latest Codex rerank preview
?          show full help panel
q          stop playback and quit when Request is not focused
Ctrl+Q     stop playback and quit at any time
```

Arrow keys remain text-editing controls while the Request or Memory editor is focused, and navigate rows inside Setup, Listening History, Disliked Tracks, or Data & Privacy. Typed `c`, `d`, `h`, `l`, and `u` remain ordinary text while either editor is focused. Volume is preserved while Tonepath switches tracks in the current TUI process, but Player Core v1 does not persist it across app restarts.

Press **Space** once to play the loaded path through to the end. Planning a Request or loading History still waits for you to start playback. Press `m` to cycle through these TUI-only modes:

```text
Continue Path  play through the queue once (default)
Manual         stop after each track; Space replays it, > selects the next
Repeat One     replay the current track
Repeat Path    loop the generated path from the beginning
```

At **Path complete**, you can still like or dislike the last track with `l` or `u`. Skipping the last track shows **End of path** instead. In either case, Space replays the loaded queue from the first track without selecting new music. The queue length is not time spent listening. Use `/` to edit the Request or `n` to start a new one. Stopping with `x` keeps your place in the queue; Space restarts that track.

Use `>` when you simply want to hear the next candidate. Use `s` when the track is wrong for this moment and Tonepath should rebuild the rest of this path. Use `l` for a stable Like. Use `u` for a stable Dislike: the current queue keeps playing unchanged, but future Requests hide that track.

Press `h` outside Request or Memory input to open **Disliked Tracks**. Browsing does not interrupt the current song. `Space` explicitly previews the selected track, `x` stops the preview, and `Enter` restores the track to Neutral. Returning with `Esc` keeps the original path loaded; press `Space` in the player to start its current track again.

Both `Space` here and `feedback play` check the recording before interrupting playback. If the file is offline, reconnect it. If you moved or replaced it, run `tonepath scan`. A verified move or tag edit keeps the same recording. You can undo a Dislike while offline; an old list cannot clear a newer Like or a different recording's Dislike.

Press `i` to see where new Requests go and whether Memory can use AI. `AI Assist Ready` means Smart has consent and a provider key, not that a network call succeeded. `Memory AI` means Requests stay local. Saving a note with `Ctrl+S` is always local; only an explicit summary or suggestion action can send Memory text. CLI Memory and profile commands can still use `--llm --confirm` for one task without changing the saved policy. Audio analysis stays local.

Preview the selected path and `mpv` command without playing audio:

```bash
uv run tonepath start "from irritated to focused in 30 minutes, no vocals" --dry-run
```

**How long will it play?** The CLI and the TUI Path bar show the requested time and the length of the queued music separately.

- `focus for 30 minutes` or `专注听半小时`: aim for about 30 minutes of music in total (`Target 30m`).
- `focus in 30 minutes` or `半小时后进入专注`: aim to start the first focus song around minute 30 (`Goal at 30m`), then play that whole song. The queue will normally be longer than 30 minutes.
- `1.5 hours`, `an hour and a half`, `一个半小时` and `一小时三十分钟` all mean 90 minutes. `一刻钟` means 15 minutes. Give one time goal per request.
- With no explicit time, the default is still up to two songs per phase. Use `--limit-per-phase N` with `listen` or `start` to request fixed counts instead of timing.

Tonepath uses whole songs. If a better fit runs a little past an internal transition, Tonepath can keep it rather than pick a weaker match to save a few seconds. Your requested end or arrival time takes priority over those internal transitions.

For a short listening duration, one of the next two songs can bridge the opening and the goal if it fits the middle stage and leaves enough time for the goal. Otherwise you may hear fewer stages. Tonepath won't add a song just to fill the gap.

This is a plan for continuous listening, not a timer. Tonepath never repeats music to pad a short library. It uses tracks with known lengths for timed paths. If none are measured, it falls back to track counts and shows `Queue unknown`. Skips, pauses and repeat modes change your actual listening time. Feedback adjusts only the remaining part of the path; exact History replay keeps the saved order.

Run playback in the background and stop only Tonepath-managed `mpv` later:

```bash
uv run tonepath start "from irritated to focused in 30 minutes" --background
uv run tonepath stop
```

## Saved Sessions and Exact Replay

With playback history on, Tonepath stores the final queue for every non-dry-run CLI or TUI session. The snapshot keeps the original order, phase, score, confidence, explanation reasons, title, artist, and local path. If feedback rebuilds the future queue, Tonepath updates the snapshot so history reflects what the session actually became.

With history off, new Requests, queue snapshots, plays and temporary feedback are not saved, including on replay. Skip and other adjustments still work in the TUI. Explicit Memory saves, Likes, Dislikes and applied preferences persist. Switching history off does not erase existing data or change AI consent.

Clearing History retires the session IDs in this database. If you clear it from another terminal, an already loaded path can still play and respond to adjustments, but it cannot write back to History. Submit a new Request to start recording again with history enabled.

List sessions that were actually played or explicitly saved:

```bash
uv run tonepath history list
uv run tonepath history list --saved-only
uv run tonepath history list --all
```

Inspect and bookmark a useful path:

```bash
uv run tonepath history show 42
uv run tonepath history save 42 --name "写代码但别太困"
uv run tonepath history unsave 42
```

Exact replay loads the saved queue in order without selecting tracks again. New sessions also save how Tonepath understood your timing and constraints, including Smart interpretations. If you skip or adjust a replay, those original requirements still apply. For older sessions, Tonepath uses the saved phases and local parsing to recover missing details where possible.

To replay a saved queue:

```bash
uv run tonepath history replay 42 --dry-run
uv run tonepath history replay 42
uv run tonepath history replay 42 --background
```

Replay and playlist export skip missing or replaced recordings. The original titles remain visible in History. Replay stops if no playable files remain. Older queue entries without an audio fingerprint are marked `unverified`: the indexed file can still play, but Tonepath cannot confirm the original recording. Sessions without any queue snapshot remain viewable; `history show` prints a copyable `tonepath listen` command for generating a new path from the original Request.

Export one session for local inspection or another local player:

```bash
uv run tonepath history export 42 --output ~/Desktop/tonepath-session-42
```

The output contains `session.json` and `playlist.m3u8`. The JSON includes the Request, phases, queue evidence, session feedback, and omitted files. Both files may contain absolute local music paths, so keep the bundle on trusted local storage. Tonepath refuses to overwrite a non-empty output directory. History export never includes Memory, API keys, the complete library, or another session.

## Advanced Analysis

Store source-attributed local metadata enrichment:

```bash
uv run tonepath enrich --provider local
```

Store local basic feature rows:

```bash
uv run tonepath analyze --features basic
uv run tonepath analyze --features vocalness
uv run tonepath analyze --features vocalness --method spectral
```

Optional faster MIR adapter:

```bash
uv sync --extra mir
uv run tonepath analyze --features mir --method essentia --limit 20
```

Essentia MIR stores BPM, loudness, and energy in `track_features`, and stores descriptors such as key, scale, danceability, and dynamic complexity as source-attributed enrichment records. This is the preferred local route for rhythm, tonal, and energy features.

Optional section evidence for already scanned files:

```bash
uv run tonepath analyze --features sections --only-missing
uv run tonepath analyze --features sections --method essentia-tf --only-missing
```

The first command needs only FFmpeg. It reports the opening and ending 15 seconds, the middle's median short-term loudness, and the loudest sustained 15 seconds **inside the middle** with its start time. It also records the preceding 15 seconds and the same meter's integrated loudness for the whole song. Levels are in LUFS, not instantaneous peaks. Tracks under 30 seconds are skipped; the sustained middle window requires 45 seconds. These fixed windows do not identify musical structure.

The second command uses the installed local voice model to backfill the highest average over ten consecutive predictions (about 16 seconds) and its approximate start time. This is a model estimate, not proof of singing. New Essentia-TF tag analyses already save it without an extra inference pass.

Each command prints and stores its own compact summary in `track_enrichment`. Neither raw frames nor audio clips are stored. Use `--limit 5` to try a small batch or `--force` to remeasure. These summaries do not change readiness, recommendations, or playback.

Optional slow separation fallback:

```bash
uv sync --extra models
uv run tonepath analyze --features vocalness --method audio-separator --only-missing --limit 20
uv run tonepath analyze --features vocalness --method demucs-cli
```

`audio-separator` is a slow local source-separation fallback, not the primary route for music understanding. It is installed only when you run `uv sync --extra models`, and its first real run may download model files into Tonepath's local cache. Full-song separation can take several minutes per track on CPU or Apple Silicon acceleration, so run it before listening; Tonepath never runs source separation during playback. `demucs-cli` remains available for users who already have a separate `demucs` command on PATH.

If you want both optional stacks in the same project environment:

```bash
uv sync --extra mir --extra models
```

For music tags use `--method essentia-tf`. Plain `essentia` provides MIR descriptors, not a tagging model.

```bash
uv run tonepath models doctor
uv run tonepath models setup essentia-tf
uv run tonepath analyze --features tags --method essentia-tf --limit 20
uv run tonepath analyze --features affect --method essentia-tf --limit 20
```

The setup command creates a separate Python 3.11 runtime under `TONEPATH_HOME/runtimes/essentia-tf-py311/` and downloads Essentia model files under `TONEPATH_HOME/cache/models/essentia/`. This keeps the main Tonepath environment clean. Playback and TUI never run tagging or affect models in real time; they only read stored SQLite evidence.

The `affect` tier stores arousal and valence in `track_features`, then derives a readable affect profile such as `sadness`, `uplift`, `calmness`, `tension`, `warmth`, `darkness`, and `brightness` from Essentia mood/theme tags plus arousal/valence. These axes are evidence for selector and benchmark logic; they do not replace the raw model tags. Essentia model files are suitable for a local prototype, but their upstream models may carry non-commercial license terms, so do not treat this path as a commercial-ready default without reviewing the upstream licenses.

Experimental music-text bake-off:

```bash
uv run tonepath models setup clap
uv run tonepath analyze --features embedding --method clap --changed-only
uv run tonepath eval bakeoff --engine selector --engine clap --engine hybrid --limit 8
```

The CLAP path is evaluation-only. It creates a separate runtime under `TONEPATH_HOME/runtimes/clap-py311/`, stores model/cache files under `TONEPATH_HOME/cache/models/clap/`, and stores per-track embeddings under `TONEPATH_HOME/cache/embeddings/clap/`. The `hybrid` bake-off engine uses selector-safe candidates first, then adds a bounded CLAP semantic bonus inside that safe pool. It does not change `listen`, TUI playback, selector weights, profile rules, or the SQLite schema. MuQ-MuLan remains a later candidate if CLAP does not improve Chinese or emotion-transition benchmark cases.

Model analysis is resumable and incremental:

```bash
uv run tonepath analyze --features vocalness --method audio-separator --only-missing
uv run tonepath analyze --features vocalness --method audio-separator --changed-only
uv run tonepath analyze --features vocalness --method audio-separator --force --limit 5
```

By default, model methods skip existing results from the same method. Use `--force` to recompute. Use `--limit` for small batches and rerun with `--only-missing` after an interruption.

## How Selection Stays Safe

Your Request comes first. A Like, an applied preference, or an exact time match cannot push a clear conflict ahead of a suitable alternative in the same phase. For example, a favorite march can still play when you want energy, but is a fallback for quiet focus. A borderline vocal estimate isn't proof of singing. If only conflicting tracks remain, the selection reasons explain the fallback. Disliked tracks stay excluded.

Tonepath does not treat "quiet" or "instrumental" as automatically good. The selector combines local evidence such as BPM, loudness, energy, vocalness, arousal, valence, and derived affect tags. In low-stimulation phases such as sleep, calm, decompression, and gentle focus, it also applies a semantic safety layer from local metadata and model tags.

“Wake me up, but not too loud” keeps the same energy and tempo targets. Tonepath favors less loud recordings among comparable tracks. This changes song selection, not playback volume. Likewise, “focus, gently uplifting” keeps the focus path and favors a slightly brighter mood. Neither preference forces a different queue.

The safety layer demotes candidates that look risky for calm listening even when their numeric audio features look acceptable. Examples include march-like, choral or vocal-ensemble, epic, dramatic, ceremonial, anthem-like, showpiece, or very fast/vivace cues. These rules are not hardcoded to specific songs; they are derived from title, artist, genre, filename, and source-attributed tags. When a candidate is demoted this way, its reasons include text such as `semantic risk: march_like for low-stimulation phase`.

For "sad -> gently uplifting" requests, Tonepath uses a `hold -> stabilize -> lift` path. The final `lift` phase gives a small bonus to tracks with higher valence, warmth, or uplift evidence, but only when they are still low-stimulation safe. High energy, high loudness, high vocalness, or semantic-risk candidates do not get this bonus. This is meant to make the path slightly brighter without turning it into a loud or forced happy playlist.

"Calm, but not gloomy" (`平静下来，不要压抑`) keeps the calm path. The `avoid_gloom` constraint lowers scores for tracks that sound sad or dark according to local estimates. It doesn't reward louder or happier songs. Missing mood evidence has no effect, and the same songs can still win. The word "gloomy" alone doesn't request a lift or a filter.

CLAP and `hybrid` remain evaluation tools. They help test whether music-text retrieval can improve semantic ordering, but they do not drive normal `listen` results. The default recommendation path still uses the local selector first because it can enforce no-vocals, low-stimulation, evidence quality, and state-transition constraints more predictably.

## Evaluation and Audit

Evaluate selection quality without playback or profile writes:

```bash
uv run tonepath eval intent
uv run tonepath eval intent --json
uv run tonepath eval intent --pairs
uv run tonepath eval intent --pairs --json
uv run tonepath eval path "我很焦虑，想二十分钟后平静下来，不要压抑"
uv run tonepath eval path "focus for 45 minutes, no vocals" --json
uv run tonepath eval path --suite
uv run tonepath eval path "focus for 45 minutes, no vocals" --compare-preferences
uv run tonepath eval path --suite --compare-preferences --json
uv run tonepath eval selection "我现在很烦，想半小时后进入写代码状态，不要人声" --limit 8
uv run tonepath eval selection "我现在很烦，想半小时后进入写代码状态，不要人声" --json
uv run tonepath eval suite --limit 5
uv run tonepath eval suite --json
uv run tonepath eval bakeoff --engine selector --engine clap --engine hybrid --limit 8
uv run tonepath eval diagnose --limit 8
uv run tonepath eval profile "我要写论文，四十五分钟，低刺激，最好不要人声" --limit 8
uv run tonepath eval audit "我现在很烦，想半小时后进入写代码状态，不要人声" --json
uv run tonepath eval audit "我现在很烦，想半小时后进入写代码状态，不要人声" --codex --web --limit 12
uv run tonepath eval rerank "我现在很烦，想半小时后进入写代码状态，不要人声" --latest
```

`eval intent` checks the packaged Chinese/English regression cases. Add `--pairs` to check harder comparisons: “sleepy” and “tired” should both allow a focus goal, while “focus for 30 minutes” and “focus in 30 minutes” need different timing. Each side must match its own expected fields. The text report shows failed pairs; `--json` includes both sides of every pair.

The paired checks run offline without a library. Local cases test parsing. Smart cases pass simulated replies through the real response cleanup and planning code, not a provider. A reported mismatch is a diagnostic result, not a command error. These deliberately difficult examples do not estimate everyday accuracy or listening quality.

**What would play?** `eval path` checks the complete queue for a new Request, using your current Likes, Dislikes and applied rules. It opens the library read-only and never starts playback. The report separates the first three tracks from the whole path, shows skipped phases, and names the track numbers behind warnings. Add `--json` for every track in playback order, with scores, reasons and missing evidence. A rule affecting a score doesn't necessarily change the order.

If a phase runs out of suitable choices, the player marks the fallback with `!` and `eval path` reports a `request_conflict` warning at that track number. Independent checks can still flag other risks or fail the path. A `?` for weak evidence about vocals is uncertainty, not a confirmed conflict.

“Calm down in 20 minutes” measures when the first calm track starts. “Listen for 20 minutes” measures the whole queue. Whole songs may run short or long; the report shows the difference, not a timing grade. Without a time request there's no target. A pass does not measure how the music makes you feel.

Even in Smart mode, evaluation parses locally by default. To evaluate a single request with your configured Smart provider, use `uv run tonepath eval path "focus in 20 minutes" --llm --confirm`. This requires AI Assist consent and a provider key. Only the request goes to the intent parser; provider errors stop the evaluation. `eval path --suite` always runs locally and applies the built-in checks to complete paths.

**Did an extra request make a difference?** Compare two full prompts with the same library and preferences:

```bash
uv run tonepath eval path "focus for 45 minutes" --compare-request "focus for 45 minutes, no vocals"
uv run tonepath eval path "calm down" --compare-request "calm down without making it gloomy"
uv run tonepath eval path "想提神三十分钟" --compare-request "想提神三十分钟，但不要太吵"
```

Look for three things: did Tonepath recognize the extra constraint, did it change scores or conflict flags, and did the actual queue change? The same songs can still win. A uniform score shift alone doesn't change the order. If the starting state, destination or timing changes, or the parser finds no single constraint difference, the report says `Not isolated` instead of attributing the changes to one phrase.

For each phase the comparison scores the same eligible tracks before earlier picks and duplicate removal. The queue itself uses normal playback selection. Averages count each selected track once, skip missing measurements and show coverage. The range describes available candidates, not a pass threshold. Use `--json` for both full reports and individual changes. This comparison is local only; use it separately from `--suite`, `--compare-preferences` and `--llm`.

**Where might a quiet path get loud?** After collecting FFmpeg section evidence, find passages to audition:

```bash
uv run tonepath eval sections "sleep, quiet for 20 minutes"
uv run tonepath eval sections --suite
uv run tonepath eval sections --suite --json
```

The check reads saved measurements for the normal local queue. It does not decode audio, play, call AI or change rankings. For calm, focus or explicitly quiet requests, check the timestamp in each marked song:

- `above track`: the strongest middle 15 seconds are at least 6 LU above the song's integrated loudness. This can be a gradual build.
- `local rise`: that passage is at least 6 LU above the preceding 15 seconds **and** at least 3 LU above the song overall. Both windows must be outside the opening 15 seconds. A quiet intro alone is not a reason to flag a song.

These are listening prompts, not validated thresholds for disturbance. Only the strongest window is checked; an earlier change can go unnoticed. Other requests are comparisons only. The suite counts repeated positions separately from distinct tracks. Use `--json` to see all positions, including missing evidence. Refresh older summaries without the two reference levels once with `uv run tonepath analyze --features sections --force`.

**Did you actually hear vocals?** Review short passages locally, without teaching Tonepath your preferences:

```bash
uv run tonepath eval review vocals --list
uv run tonepath eval review vocals
uv run tonepath eval review vocals --track 75  # replay or correct a listed ID
```

The list looks for a low whole-song vocal score (at most 0.40) but a high sustained score (at least 0.65). These are ambiguous examples, not confirmed singing or a representative sample. If voice windows are missing, run `uv run tonepath analyze --features sections --method essentia-tf --only-missing` with the local model installed. Review itself never runs analysis or contacts a provider.

Stop regular playback first. The second command plays about 16 seconds per pending clip with mpv, without showing the song name or scores. Press **1** for audible lyrics, **2** for wordless vocals (including humming), **3** for instruments only or **4** if unsure. Label only what you heard in the clip. Press **r** to replay, **s** to leave it pending or **q** to quit. No Enter needed. An answer, including “unsure”, is saved immediately; run again to resume.

`TONEPATH_HOME/reviews/vocals.jsonl` stores only the audio fingerprint, start, length and label. Copies of the same recording and window share an answer. The latest answer wins. These labels do not create playback history, feedback or rules, and do not affect recommendations.

**What happens when I adjust a path?** Compare one player action on the first song or try all three independently:

```bash
uv run tonepath eval feedback "focus for 45 minutes, no vocals" --action quieter
uv run tonepath eval feedback --suite
uv run tonepath eval feedback --suite --json
```

Each action starts from the same queue and preferences. This local check does not play music, contact AI or save anything. `quieter` (+) looks for lower estimated energy, `more-energy` (-) for higher energy and `no-vocals` (v) for lower estimated vocalness. Requests already avoiding vocals are marked separately for v.

Compare the next song, up to three upcoming songs and all remaining songs. Each song counts once, excluding the current one. Missing measurements make that comparison unknown. Direction compares means rounded to four decimals, not perceived loudness or a listening verdict.

Timing includes the current song. Target error compares the absolute distance from the requested total duration or arrival time. New conflicts identify tracks newly flagged under the adjusted or original phase targets. Use `--json` for a list of comparisons with track IDs, upcoming features and timing.

**Does every path start the same way?** Compare the built-in requests or supply two or more of your own:

```bash
uv run tonepath eval repetition
uv run tonepath eval repetition "sleep, quiet" "calm down" "focus, no vocals" --json
```

This read-only check builds new paths locally. It doesn't read listening history or measure how often you actually heard a song. Compare Baseline (no Likes or rules), Likes Only, Rules Only and Personalized (both). Disliked tracks stay out in every run.

- **Openers** counts distinct first songs over nonempty paths. **Tracks** counts distinct songs across those paths. **Same start** counts request pairs with the same opener.
- **Overlap** averages the fraction of shared songs over all distinct songs in each pair of queues, ignoring order. **Across goals** only compares different destinations, so two translations of the same goal won't count against each other there. Empty paths are skipped; no pairs means `n/a`.
- **Pool** counts distinct songs without known conflicts for the actual opening phase. **Close** excludes the opener and counts others within one point of the best conflict-free score. **New** counts those not already in the queue. This is a score comparison, not a guarantee that a swap would fit the timing or sound right.

Repetition uses the same recording matches as new paths. Each supplied request counts once per occurrence. Use `--json` for the ordered track IDs, opening phase and alternative counts under each preference setting.

`eval suite` runs a small built-in set of product prompts on fixed-size candidate samples and flags likely quality problems such as high vocalness in no-vocals results, high stimulation in focus/decompress phases, or low-evidence top candidates. It is read-only: it does not create sessions, playback rows, feedback, or profile rules.

`eval bakeoff` compares the normal selector against optional experimental engines. CLAP uses deterministic English text probes derived from parsed intent so Chinese prompts are evaluated through the same structured intent layer. The `hybrid` engine keeps the selector as the safety layer and only uses CLAP as a small semantic reranker. Bake-off output is advisory only.

Both commands start from the same accessible, prepared files in your configured library, excluding Dislikes and verified copies. **CLAP coverage** counts eligible files with usable cached audio vectors, before duplicate songs are collapsed. With partial coverage, CLAP can only rank the covered subset; hybrid still scores the rest locally. Comparisons are then inconclusive. Run `tonepath analyze --features embedding --method clap` to fill gaps after setting up CLAP. If no files qualify, follow the library guidance instead.

`eval diagnose` summarizes why scenarios are failing. The headline PASS/WARN/FAIL counts describe the selector, not all three engines. Each engine uses the same local feature confidence for a given file. Hybrid may withhold a semantic bonus because of a local risk even when the vector is present.

**Did my preferences change the path?** `eval path --compare-preferences` uses the same parsed request and library twice. Baseline ignores Likes and applied rules; Personalized uses both. Both exclude Dislikes. Compare timing, added or removed tracks, changes in order or phase, and warnings that appeared or disappeared. A warning that follows the same song to a different position is not a new risk.

`eval profile` isolates the effect of applied rules on a fixed-size sample, keeping Likes in both runs.

`eval audit` writes a local evidence pack under `TONEPATH_HOME/cache/audit/`. With `--codex`, Tonepath invokes Codex in read-only mode against the packaged Tonepath DJ audit skill in `src/tonepath/resources/codex/skills/tonepath-dj/`. With `--web`, Codex may use web search for cited context. Codex audit is opt-in and does not play audio or mutate the database.

`eval rerank --latest` reads the newest Codex audit result whose evidence prompt matches the current prompt, then prints an advisory queue: `keep` stays in order, `demote` moves later, `reject` is excluded from the suggested queue but still shown with its reason, and unaudited candidates keep their original order. It is read-only and does not change selector weights, playback queues, sessions, feedback, or profile data.

## Profile Learning and LLM Boundaries

Stable reactions remember what you think about a song across Requests:

```bash
uv run tonepath feedback reactions
uv run tonepath feedback reactions --state disliked
uv run tonepath feedback like [TRACK_ID]
uv run tonepath feedback dislike [TRACK_ID]
uv run tonepath feedback clear [TRACK_ID]
uv run tonepath feedback play TRACK_ID --background
```

Without `TRACK_ID`, Like/Dislike/Clear target the song currently playing through Tonepath. `feedback play` is a local preview: it does not call the selector or create a recommendation session.

Like gives a song a small edge when two songs fit a stage about equally well. It doesn't reserve the opening slot, and repeated Likes don't stack. Dislike excludes the song from future paths until cleared. Neither changes the current path or playback position.

Dislike also hides byte-for-byte copies in your current library, even if another copy has a Like. Matching titles alone don't count. Only the tracks you explicitly Disliked appear in the list. Clear the Dislike on the listed track to restore its copies; any separate Likes are preserved. Exact History replay still uses the saved queue.

Each Request uses the preferences in effect when you submit it. Reaction badges update immediately, but Skip, quieter, more energy, and no vocals rebuild the remaining path using the original preferences. The Why panel describes the choice at selection time. Exact replay loads the saved order; later adjustments use preferences from when you loaded it. Deleting Personalization clears those preferences even for a loaded path, without stopping playback.

While a song is playing or paused, run `tonepath current` to see its session ID and `tonepath explain current` to see why it was chosen. Tonepath checks which file mpv is playing and reads the saved reasons for that song, even after the playlist advances.

The following commands record feedback for that same song and session. They don't control playback or rebuild a running TUI queue. If playback has stopped, history is off, or you're previewing a song without a saved path, Tonepath won't invent an explanation or save session feedback. You can still Like or Dislike a song by ID.

```bash
uv run tonepath feedback skip
uv run tonepath feedback too-loud
uv run tonepath feedback too-slow
uv run tonepath feedback no-vocals
```

The CLI's `feedback skip`, `too-loud`, `too-slow` and `no-vocals` commands record feedback for the playing track with history on. They don't control playback or rebuild a live queue.

In the player, choose the action that matches what you mean:

- `>` **Next**: move forward without giving feedback.
- `s` **Skip**: move on and rebuild the remaining phase slots without adding extra tracks.
- `+`, `-`, `v` **Adjust this path**: choose calmer, more energetic, or less vocal tracks next. The current song keeps playing at the same volume.
- `u` **Dislike**: hide this song from future Requests without interrupting it now. Use `h` to review or restore hidden songs.

After `s`, `+`, `-` or `v`, check the Events line. `2 positions changed` can mean two songs swapped places, not necessarily two new songs. Up Next briefly marks changed positions with `→`. Press `e` to compare the previous and new titles by path number. Skipping to the next planned song doesn't count as a replacement.

`Same track order` means the same songs stayed in the same order, even if the target changed. These adjustments apply to this path only.

Asking for more energy keeps the original stage's safeguards. For example, a low-stimulation focus request still favors non-dramatic tracks, and pressing `v` still discourages vocals. If no conflict-free option remains, the player marks the fallback with `!`.

For example, pressing `+` at bedtime won't lower that song's ranking on tomorrow's run. With history on, temporary feedback can inform suggestions, but only applying a suggestion creates a lasting preference. Older feedback is kept as evidence and no longer directly lowers scores. Saved paths and their original explanations are unchanged.

The Path bar's `Target 30m` is the requested duration, not a promise that the selected songs total exactly 30 minutes. The Now panel shows the current song's real playback time.

If shorter songs would leave you further from your time goal after `+`, `-` or `v`, Tonepath may add suitable whole songs. For “listen for 30 minutes” they go at the end. For “focus in 30 minutes” they go before the first focus song. A path can still finish early if the remaining songs are a poor fit.

Inspect and manage profile learning:

```bash
uv run tonepath profile inspect
uv run tonepath profile suggest
uv run tonepath profile suggest --llm --memory --confirm
uv run tonepath profile suggest --codex --memory
uv run tonepath profile apply <suggestion-id>
uv run tonepath profile apply-group <group-id>
uv run tonepath profile dismiss <suggestion-id>
uv run tonepath profile remove-rule <rule-id>
uv run tonepath profile remove-rule <rule-id> --confirm
uv run tonepath eval profile "我要写论文，四十五分钟，低刺激，最好不要人声" --limit 8
```

Choose what to include:

- `profile suggest` uses feedback and track reactions locally. Adding `--llm` or `--codex` still excludes Memory unless you also pass `--memory`.
- `profile suggest --llm --memory --confirm` and `profile suggest --codex --memory` add the Memory Profile, not raw notes.
- `memory suggest --llm --confirm` and `Ctrl+G` then `g` in the TUI also include up to 20 recent unconsolidated notes.

All three share one pending list. Nothing changes until you apply a suggestion. Applied suggestions become local `profile_rules`; selector explanations show profile-rule impact when a rule changes a candidate score. Suggestion groups let you apply complementary rules together.

Review the full set of changes before applying a group. Use the group ID from the latest `profile inspect`, not an old position or a scope name. If the rules have changed, review the refreshed list and confirm again.

Use `profile dismiss` to hide a pending suggestion from this batch without deleting its evidence. A later batch may suggest it again. If several batches share the same suggestion ID, use `Ctrl+G` in the TUI to review and dismiss a specific group.

To remove one active preference, find its ID in `profile inspect`. Preview with `profile remove-rule ID`, then add `--confirm`. Memory notes, reactions, feedback, other rules, history, and the loaded path stay intact. If the original suggestion is still cached and no other rule covers it, you can review it again. Removing a rule does not restore an older version.

In the TUI, `Ctrl+G` opens local Suggestions. Use the arrows or click a row to review the group. Press Enter on the row to apply it, or Tab to **Dismiss** and press Enter to ignore the group. `Ctrl+P` shows your Memory Profile and any active preferences. Select a rule, Tab to **Remove...**, then confirm or cancel. Changes affect future Requests only.

Suggestions must be global or match a supported phase. Tonepath checks the target, threshold and weight before allowing a suggestion to change your preferences.

## Private Memory and Tree-Hole Notes

Memory is separate from ad-hoc listening requests. A request asks Tonepath to make a path now. Memory is where you can paste a short complaint, a long monologue, or recurring listening context that should later shape your profile.

Raw memory entries are appended to a local JSONL log for traceability. The user-facing file is the consolidated Markdown profile:

```text
TONEPATH_HOME/memory/logs/memory-log.jsonl
TONEPATH_HOME/memory/profile.md
```

`memory/profile.md` is the single user-facing Memory Profile shown by both `memory show` and `profile inspect`. It is local context for you and optional LLM/Codex suggestions; it does not directly change selection.

Older installations may have feedback reports in `profile/memory.md` and `profile/evidence/latest.md`. Only `profile memory write` and `profile evidence write` refresh these reports. If the Memory Profile is missing, an explicit AI request with `profile suggest --memory` falls back to the reports' marked Human Notes, not generated sections. An existing profile, even an empty one, takes precedence. Use `memory edit` to bring over any notes you want to keep. Reports belong to Personalization, not Memory; nothing is migrated automatically.

Add memory without changing recommendations:

```bash
uv run tonepath memory add "最近写代码很烦，听到人声会更乱"
uv run tonepath memory add --stdin
```

View or edit the consolidated profile:

```bash
uv run tonepath memory show
uv run tonepath memory edit
```

Update the Markdown profile from new logs with explicit LLM opt-in:

```bash
uv run tonepath memory consolidate --llm --confirm
```

You can keep adding notes while AI is working. New notes wait for the next summary. If you save an edit to the profile, finish another summary, or clear Memory or Personalization before the reply arrives, Tonepath discards the outdated result. Review the current notes before retrying.

Generate pending profile suggestions from the memory profile, new logs, and feedback evidence. Viewing the list stays local. Pressing `g` in the Suggestions table requests AI generation when enabled. Feedback includes state labels instead of previous Request text. Tonepath filters recognizable credentials and local paths, but avoid putting secrets in notes or metadata.

```bash
uv run tonepath memory suggest --llm --confirm
uv run tonepath profile inspect
uv run tonepath profile apply <suggestion-id>
```

Memory-derived suggestions are advisory until applied. `profile delete --all` clears profile rules, stable track reactions, sessions, feedback, profile Markdown/evidence, and pending suggestions, but it does not delete raw memory logs or `memory/profile.md`; those are private user-authored context.

In the TUI, press `Ctrl+O` to write a note. An **Unsaved draft** survives switching panels, but not quitting.

- **Keep it local:** `Ctrl+S` saves the note without calling AI or changing the profile.
- **Update the summary:** `Ctrl+Enter` saves first, then asks AI Assist to summarize saved notes. With an empty editor it retries previously saved notes. If AI is unavailable, your saved notes stay local. If your terminal doesn't send this shortcut, save locally and use the consolidate command above.
- **Read or change preferences:** `Ctrl+P` separates the summary (context only) from active preferences. From the rules, press `Shift+Tab` to read the summary and `PgUp/PgDn` to scroll. `Ctrl+G` opens suggestions locally; `g` requests new ones with AI. Only applying a suggestion changes future recommendations. Playback and the current queue stay intact.

Optional LLM prompt parsing:

```bash
uv run tonepath llm doctor
uv run tonepath parse --llm "我现在很烦，想半小时后进入写代码状态，不要人声"
```

LLM parsing uses DeepSeek or Qwen API keys from environment variables or `.env`. It only parses user intent; it must not invent BPM, vocalness, genre, artist metadata, or other audio facts.

`parse --llm` shows the request the player would use, not the raw reply. Missing or invalid fields keep their local values. For example, if you ask for quiet sleep music and AI omits the goal, the path still leads to calm. AI can add constraints but cannot remove locally recognized constraints or change an explicit listening duration or arrival time.

If only AI recognizes the time, the player uses the supplied minutes as total listening time unless the reply explicitly identifies an arrival goal.

## Config

Tonepath reads `config.toml` from `TONEPATH_HOME` when set. Otherwise a source checkout named `tonepath` uses `.tonepath/` next to the checkout; other installations default to `~/.tonepath/`. Run `uv run tonepath status` to see the data directory in use.

Setup and `config add-music-dir` save new folders as absolute paths. For example, entering `songs` while in `/work/radio` saves `/work/radio/songs`. Running `scan songs` still scans a folder relative to the current directory just once, without changing Setup.

Older settings such as `music_dirs = ["songs"]` don't record where you entered them. Tonepath interprets them relative to the project root in a source checkout, or the folder containing `config.toml` in an installed package. Check **Music directories** in `tonepath status`. If a folder points to the wrong place, replace it in Setup. Reading the config does not rewrite it.

Example configuration:

```toml
music_dirs = ["~/Music"]
player = "mpv"
network_mode = "offline"

[privacy]
send_to_llm = false
store_play_history = true

[models]
mode = "balanced"
allow_setup = false
allow_online = false
preferred_tagger = "essentia-tf"
separator_fallback = "off"

[experience]
mode = "private"

[ui]
theme = "warmline"

[llm]
provider = "deepseek"
```

Useful commands:

```bash
uv run tonepath config show
uv run tonepath config add-music-dir /path/to/music
uv run tonepath setup --preset smart --llm-provider qwen --dry-run
uv run tonepath doctor
```

Set `TONEPATH_HOME` to use an isolated config and data directory for tests or alternate profiles. The repo-local `.env` may also define this value for development:

```bash
TONEPATH_HOME=/tmp/tonepath-demo uv run tonepath config init
```

## Data and Privacy

Tonepath is offline by default. Audio files, full library data, Memory, and playback history stay local unless an optional online action is explicitly enabled.

Privacy Center groups local data into five understandable categories:

| Category | What it contains | Privacy Center v1 |
| --- | --- | --- |
| Memory | private notes, `memory/profile.md`, consolidation evidence | inspect, export, delete |
| Personalization | track reactions, feedback, active rules, profile evidence, pending suggestions | inspect, export, delete |
| Listening History | Requests, paths, queue snapshots, bookmarks, plays, audit evidence | inspect, export, delete |
| Library Evidence | tracks, audio features, enrichment, embeddings, separated evidence | inspect only |
| Models & Storage | model files, isolated runtimes, package caches | inspect only |

Inspect without creating a database or cache:

```bash
uv run tonepath privacy status
uv run tonepath privacy inspect
uv run tonepath privacy inspect --json
uv run tonepath profile inspect
```

`privacy inspect` reports records and known local file sizes. SQLite is shared by several categories, so Tonepath reports the database size once instead of inventing a per-category database size. It does not follow symlinks or scan the size of configured music directories.

Export an owner-only, sanitized personal-data package:

```bash
uv run tonepath privacy export --output ~/tonepath-personal-data
```

The bundle contains Memory, personalization, feedback, listening history, and sanitized settings. It excludes raw SQLite, audio files, models, runtimes, and rebuildable caches. Tonepath filters recognizable keys and local paths in exports and AI evidence without editing your original notes. Review free text before sharing. Tonepath shows the current external-processing policy, provider, and whether a key exists, but it does not record a transmission history.

Deletion is preview-first. Without `--confirm`, nothing is changed:

```bash
uv run tonepath privacy delete --category memory
uv run tonepath privacy delete --category personalization --category history
uv run tonepath privacy delete --all-personal
```

After reading the exact delete/keep list, rerun the same command with `--confirm`. `--all-personal` removes Memory, Personalization, and Listening History while preserving config, tracks, audio features, model/runtime storage, caches outside those personal categories, and original music.

Deleting Personalization also clears `cache/memory` and `cache/audit`: those generated files can contain copies of reactions, feedback or personalized reasons. This keeps your original notes, editable Memory Profile, consolidation progress and saved listening paths, including their original explanations. Run a new audit to use rerank again.

Deleting Memory alone keeps pending preference suggestions, active rules and track reactions. To remove those as well, select both Memory and Personalization. Deleting History while preserving Personalization detaches feedback from deleted sessions and keeps track reactions. Deletion enables SQLite secure deletion, but Tonepath cannot promise removal from system backups, APFS snapshots, or SSD forensic recovery.

The same controls are available in the TUI. Outside the Request and Memory editors, press `d` to open **Data & Privacy**. Use `Up/Down` or `j/k` to browse, `e` to export, and `d` to open a deletion preview. Deletion runs only after you type the exact lowercase word `delete`; `Esc` returns without changing data. Inventory, export, preview, and deletion work run in the background so the interface remains responsive.

Browsing, exporting, or previewing never changes the current path. Deleting Memory or Personalization leaves the current queue alone because applied changes affect future Requests. Deleting Listening History or All Personal Data stops playback and clears the current queue only after the history database records are actually removed. Library Evidence and Models & Storage are visible but read-only in this first version.

The older command remains available and now uses the same category helpers:

```bash
uv run tonepath profile delete --all
```

It removes Personalization and Listening History, but preserves raw Memory notes and `memory/profile.md` as well as scanned tracks, audio features, model storage, and music files.

Local test music and secrets belong outside git. The repository ignores `songs/`, `.venv/`, `.env`, caches, and local database files. Commit `.env.example`, never `.env`.

## Enrichment Boundaries

Tonepath separates music understanding into explicit tiers:

| Tier | Status | Behavior |
| --- | --- | --- |
| `local` | Implemented | Stores existing local metadata as source-attributed enrichment records. |
| `features` | Basic + optional MIR/affect | Stores local analysis rows. WAV, MP3, FLAC, and M4A can get approximate loudness, energy, conservative BPM, and spectral vocalness when decodable. Optional Essentia MIR can add stronger BPM/loudness/key/danceability descriptors. Optional Essentia-TF affect adds arousal/valence and derived mood axes. |
| `online` | Planned | Will require explicit opt-in, cache results, cite sources, and avoid sending local file paths. |

Optional model-backed analysis remains local:

| Method | Status | Behavior |
| --- | --- | --- |
| `spectral` | Default | Lightweight local vocalness proxy. No model download and no network access. |
| `essentia` | Optional MIR | Uses the `mir` extra for offline rhythm, loudness, tonal, and danceability descriptors. |
| `essentia-tf` | Workspace-local tagging and affect runtime | Uses a separate Python 3.11 runtime for Essentia TensorFlow music tagging and affect models. Results are stored as local source-attributed evidence. |
| `audio-separator` | Slow fallback | Uses the `models` extra to run local offline stem separation. Outputs are cached under Tonepath data as `model-audio-separator`, but this is not a fast music-tagging model. |
| `demucs-cli` | Compatibility adapter | Uses a separately installed Demucs CLI to estimate vocalness from the vocal stem. Results are stored as `model-demucs-cli`; this path is for advanced users who already have Demucs installed. |

Model preparation policy lives in config:

| Setting | Default | Behavior |
| --- | --- | --- |
| `models.mode` | `balanced` | `fast` runs scan/MIR only; `balanced` runs tagging when ready; `full` asks for model-backed tagging. |
| `models.allow_setup` | `false` | Persistent permission for local model setup. A run must also explicitly pass `prepare --setup-models`; permission alone never starts a download. |
| `models.allow_online` | `false` | Reserved for future opt-in online identity/LLM workflows. Audio facts stay local. |
| `models.preferred_tagger` | `essentia-tf` | Preferred local tagging runtime for voice/instrumental and music tags. |
| `models.separator_fallback` | `off` | Keeps slow source separation out of the normal user flow unless an advanced user opts in. |

Online providers are blocked by default:

```bash
uv run tonepath enrich --provider musicbrainz
```

This exits without making a network request unless future support enables `network_mode = "online"` and explicit confirmation.

## Development

Use the project-local environment:

```bash
uv sync
uv run python -m unittest discover -s tests
uv run tonepath doctor
uv run tonepath --help
```

Do not install Tonepath into a global Python environment for development. Use `uv run ...` from the repository so commands use the project-local `.venv`.
