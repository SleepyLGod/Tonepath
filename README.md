# Tonepath

[![CI](https://github.com/SleepyLGod/Tonepath/actions/workflows/ci.yml/badge.svg)](https://github.com/SleepyLGod/Tonepath/actions/workflows/ci.yml)

Tonepath is a local-first terminal player that builds a listening path from your own music.

> I feel irritated. Help me focus in 30 minutes, no vocals.

![Tonepath playing First Light, with the path from Decompress through Stabilize to Focus, the upcoming tracks and why this song was chosen](docs/assets/tonepath-tui.png)

*Midnight theme, demo library. Focus starts at 30:18. The last song plays in full, so the queue ends at 34:12.*

## Quick Start

You'll need Python 3.11+, [uv](https://docs.astral.sh/uv/), local music files and `mpv` for playback (`brew install mpv` on macOS). Private mode needs no API key.

```bash
git clone https://github.com/SleepyLGod/Tonepath.git
cd Tonepath
uv sync --extra mir
uv run tonepath setup
```

Choose your music folder and **Private**. Save the setup, then answer **yes** to prepare the library. You can decline the optional tagging models. If you skipped preparation, run `uv run tonepath prepare` before continuing.

```bash
uv run tonepath status
uv run tonepath
```

Type a request in English or Chinese. Press **Enter** to see the path, **Space** to play or pause, and **?** for help. To preview a path from the CLI without playing or saving it:

```bash
uv run tonepath listen "I feel irritated. Help me focus in 30 minutes, no vocals." --dry-run
```

## Listening With Tonepath

- **Set the timing.** “Focus in 30 minutes” aims to start the focus phase around minute 30. “Focus for 30 minutes” targets the length of the whole queue.
- **Check a choice.** Press `w` to see the audio estimates, trade-offs and preferences behind the current track.
- **Change course.** `>` moves on without feedback. `s` skips and adjusts the remaining path. Like (`l`) and Dislike (`u`) affect future requests, not the loaded queue.
- **Listen again.** By default, the player plays the path once. At the end, press Space to replay the same order. Open History with `Ctrl+L` to revisit saved paths.
- **Keep notes separate.** `Ctrl+O` opens Memory. Save a note locally or opt in to AI assistance. A suggested preference only changes recommendations after you apply it.

## Status

Tonepath is a working CLI and terminal player for local files. Setup, playback, history, feedback and privacy controls work locally. Smart mode can use an external provider with consent. CLAP and hybrid ranking remain evaluation tools.

Track analysis is approximate. A plausible queue can still sound wrong, especially across mood changes. Use `uv run tonepath eval path --suite` to check complete paths, then listen for the transitions.

## Documentation

- [User Guide](docs/user-guide.md): full CLI workflow, TUI keys, analysis/model setup, evaluation, profile learning, privacy, and config.
- [Private Radio Agent Roadmap](docs/tonepath-private-radio-agent-roadmap.md): product thesis, gaps, phases, benchmark strategy, and future direction.
- [Algorithm Backlog](docs/tonepath-algorithm-backlog.md): open questions about recommendation quality and how to test them.

## Not In Scope

Tonepath v0 does not:

- play Spotify, Kugou, NetEase, or other platform audio inside Tonepath;
- scrape platform audio URLs;
- run public radio or non-interactive webcasting;
- generate music;
- mix, overlap, or remix platform content;
- make mental health, therapy, or medical claims.

## Development

Use the project-local environment:

```bash
uv sync
uv run python -m unittest discover -s tests
uv run tonepath doctor
uv run tonepath --help
```

Do not install Tonepath into a global Python environment for development. Use `uv run ...` from the repository so commands use the project-local `.venv`.

## License

Tonepath source code is licensed under Apache-2.0.

The license covers this software project only. It does not grant rights to user music libraries, third-party platform catalogs, generated audio from external providers, or metadata governed by external platform terms.
