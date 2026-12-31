"""Textual terminal interface for Tonepath."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from functools import partial
from math import pi, sin
from typing import Any

from rich.cells import cell_len, set_cell_size
from rich.text import Text

from tonepath import config, preparation as tonepath_preparation
from tonepath.db import TonepathStore
from tonepath.display import display_artist, fallback_track_label
from tonepath.experience import smart_plan_session
from tonepath.explanation import PREFERENCES_HEADING, explain_candidate, fit_note, phase_summary, preference_notes
from tonepath.evaluation import evaluate_rerank
from tonepath.llm import provider_config
from tonepath.memory import (
    DEFAULT_MEMORY_PROFILE,
    LAST_CONSOLIDATED_SEQUENCE_RE,
    add_memory_log,
    build_memory_evidence,
    consolidate_memory_with_llm,
    memory_profile_text,
    memory_suggestions_from_llm,
    save_consolidated_memory_profile,
    write_memory_evidence,
)
from tonepath.model_runtime import model_runtime_status
from tonepath.models import CandidateScore, FeedbackType, PreferenceSnapshot, ProfileRule, SessionPlan, Track, TrackReaction
from tonepath.playback import MpvCommandError, PlaybackControlError
from tonepath.playback_controller import EXTERNAL_STOP, PlaybackController, PlaybackState
from tonepath.preparation import PreparationEvent, PreparationOptions, PreparationResult
from tonepath.profile import (
    active_rule_payload,
    apply_suggestion_group,
    dismiss_suggestion_group,
    preference_effect,
    preference_review_groups,
    preference_scope,
    preference_source,
    profile_learning_hint,
    save_suggestions,
)
from tonepath.readiness import (
    LibraryStatus, library_status, readiness_blocks_session, readiness_label, requires_tags, status_next_action,
)
from tonepath.scanner import file_available
from tonepath.session import SessionRunner
from tonepath.tui_path import format_clock, gradient, phase_color, queue_changes, rail, render_path, spaced
from tonepath.selector import empty_path_guidance
from tonepath.tui_theme import PALETTE_BY_KEY, PALETTES, TonepathPalette, next_theme, normalize_theme

try:
    from textual import events, on
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical, VerticalScroll
    from textual.theme import Theme
    from textual.screen import ModalScreen
    from textual.widget import Widget
    from textual.worker import Worker, WorkerState
    from textual.widgets import Button, DataTable, Input, RichLog, Static, TextArea
except ImportError as exc:  # pragma: no cover - exercised before dependency install
    raise RuntimeError("Textual is not installed. Run `uv sync` before launching the TUI.") from exc

from tonepath.tui_history import HistoryLoadResult, HistoryRerunRequest, HistoryScreen
from tonepath.tui_privacy import (
    PrivacyDataDeleted,
    PrivacyScreen,
    category_delete_completed,
    database_records_cleared,
)
from tonepath.tui_reactions import (
    DislikedTracksScreen,
    ReactionPreviewRequested,
    ReactionPreviewStopRequested,
    TrackReactionCleared,
)
from tonepath.tui_setup import SetupOutcome, SetupScreen


PROMPT_PLACEHOLDER = "我现在很烦，想半小时后进入写代码状态，不要人声"
PLAYBACK_MODES = ("Continue Path", "Manual", "Repeat One", "Repeat Path")
EXTERNAL_STOP_MESSAGE = "Playback stopped or replaced in another terminal. Space to play here."


@dataclass(frozen=True)
class RequestWorkerResult:
    """Intent plan returned from a background Smart request."""

    prompt: str
    plan: SessionPlan
    intent_note: str | None
    history_source_session_id: int | None


@dataclass(frozen=True)
class PlaybackPollResult:
    """Live mpv state read for one playback generation."""

    generation: int
    state: PlaybackState


class PreferenceTable(DataTable):
    """Page through long reasons without changing the reviewed selection."""

    def action_page_down(self) -> None:
        detail = self.screen.query_one("#review-scroll", VerticalScroll)
        if detail.max_scroll_y:
            detail.scroll_page_down(animate=False)
        else:
            super().action_page_down()

    def action_page_up(self) -> None:
        detail = self.screen.query_one("#review-scroll", VerticalScroll)
        if detail.max_scroll_y:
            detail.scroll_page_up(animate=False)
        else:
            super().action_page_up()


class MemoryEditor(TextArea):
    """Handle save in the editor so it cannot overtake buffered text input."""

    def on_key(self, event: events.Key) -> None:
        if event.key == "ctrl+s":
            event.stop()
            self.app.action_save_memory()
        elif event.key == "ctrl+enter":
            event.stop()
            self.app.action_save_and_learn_memory()


class SuggestionTable(PreferenceTable):
    """A mouse click selects a row; only Enter or the Apply button commits it."""

    BINDINGS = [Binding("enter", "app.apply_memory_suggestion", "Apply", show=False)]


class PlayerQueue(DataTable):
    """Measure the queue itself, after the split pane has been laid out."""

    column_budget = 0

    def on_resize(self, event: events.Resize) -> None:
        if self.size.width > 0 and self.size.width != self.column_budget:
            self.app.refresh_queue()

    def mark_changes(self, positions: set[int], first_number: int, color: str) -> None:
        """Briefly mark changed rows without resetting scroll or touching a later queue."""

        if not positions or not self.row_count:
            return
        column = self.ordered_columns[0].key
        originals = {}
        for number, row in enumerate(self.ordered_rows, start=first_number):
            if number in positions:
                originals[row.key] = self.get_cell(row.key, column)
                self.update_cell(row.key, column, Text(f"{number:02}  →", style=f"bold {color}"))

        def restore() -> None:
            # A refreshed table has new row keys, even when the numbering is identical.
            for key, cell in originals.items():
                if key in self.rows:
                    self.update_cell(key, column, cell)

        self.set_timer(5, restore)


class RemovePreferenceModal(ModalScreen[bool]):
    """Confirm removal of one active rule, not deletion of the user's profile."""

    BINDINGS = [Binding("escape", "cancel", show=False)]
    DEFAULT_CSS = """
    RemovePreferenceModal { align: center middle; }
    #remove-dialog { width: 60; height: auto; padding: 1 2; border: round $warning; background: $surface; }
    #remove-dialog Horizontal { height: 3; align: right middle; }
    """

    def __init__(self, description: str) -> None:
        super().__init__()
        self.description = description

    def compose(self) -> ComposeResult:
        with Vertical(id="remove-dialog"):
            yield Static(Text(
                f"Remove this preference?\n\n{self.description}\n\n"
                "Only future Requests change. Notes, reactions and this path stay intact. "
                "The original suggestion may reappear, but stays off until you apply it again."
            ))
            with Horizontal():
                yield Button("Cancel", id="cancel-remove")
                yield Button("Remove", id="confirm-remove", variant="warning")

    def on_mount(self) -> None:
        self.query_one("#cancel-remove", Button).focus()

    def action_cancel(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(event.button.id == "confirm-remove")


class TonepathApp(App[None]):
    """Terminal session screen for a local Tonepath listening path."""

    TITLE = "Tonepath"
    SUB_TITLE = "Local state-transition player"
    ENABLE_COMMAND_PALETTE = False

    CSS = """
    Screen {
        layout: vertical;
        background: $background;
        color: $foreground;
    }

    #status-bar {
        height: 1;
        padding: 0 3;
        background: $surface;
        color: $primary;
    }

    #prompt-input {
        height: 3;
        margin: 0 1;
        background: $panel;
        border: round $primary;
        border-title-color: $primary;
        border-title-align: right;
        color: $foreground;
    }

    #prompt-input:focus {
        background: $surface;
        border: round $accent;
        border-title-color: $accent;
    }

    #timeline {
        height: 5;
        margin: 0 1;
        padding: 1 2;
    }

    #body {
        height: 1fr;
        padding: 0 1;
    }

    #right-pane {
        width: 2fr;
        margin-left: 1;
        overflow-y: auto;
    }

    #now-playing,
    #why-panel,
    #memory-input,
    #profile-scroll,
    #memory-suggestions {
        padding: 1 2;
        background: $panel;
        border: round $surface;
        color: $foreground;
    }

    #now-playing {
        height: 6;
        margin: 0 1;
        padding: 1 2 1 1;
        border: none;
        border-left: heavy $primary;
        margin-bottom: 1;
    }

    #up-next {
        width: 3fr;
        padding: 0 1 0 2;
    }

    #queue-heading, #why-heading {
        height: 2;
        border-bottom: solid $foreground 20%;
    }

    #queue {
        height: 1fr;
        background: $background;
        background-tint: transparent;
        color: $foreground;
    }

    #profile-rules .datatable--header {
        text-style: bold;
        color: $primary;
        background: $surface;
    }

    #profile-rules .datatable--cursor, #memory-suggestions .datatable--cursor {
        text-style: bold;
        color: $primary;
        background: $primary 16%;
    }

    #right-pane.preview {
        padding: 0 2;
        border-left: solid $foreground 20%;
    }

    #right-pane.preview #why-panel {
        border: none;
        background: $background;
        padding: 0;
    }

    #why-panel,
    #memory-input,
    #profile-scroll,
    #memory-suggestions {
        height: 1fr;
        border-title-color: $secondary;
    }

    #memory-input:focus {
        border: round $accent;
        border-title-color: $accent;
    }

    #memory-suggestions, #profile-scroll {
        padding: 0 1;
        overflow-y: auto;
    }
    #memory-suggestions, #profile-rules, #memory-input, #profile-scroll {
        border-subtitle-color: $text-muted;
    }
    #profile-scroll, #memory-suggestions { min-height: 3; }
    #memory-notice { height: auto; max-height: 3; padding: 0 1; }
    #memory-links { height: 1; padding: 0 1; }
    #profile-rules {
        height: auto;
        max-height: 6;
        border: round $surface;
        border-title-color: $secondary;
        background: $panel;
        color: $foreground;
    }
    #review-scroll { height: auto; max-height: 30%; padding: 0 1; }
    #review-scroll.review { max-height: 55%; }
    #preference-actions { height: 3; }
    #preference-actions Button { min-width: 10; margin-right: 1; }
    #apply-suggestion { width: 19; }

    #event-log {
        height: 1;
        margin: 0 1;
        background: $background;
    }

    #event-summary { padding: 0 1; color: $foreground; }
    #event-log RichLog { display: none; height: 1fr; }
    #event-log.expanded {
        background: $surface;
        height: 30%;
        max-height: 16;
        border: round $panel;
        border-title-color: $foreground;
        color: $foreground;
    }
    #event-log.expanded #event-summary { display: none; }
    #event-log.expanded RichLog { display: block; }

    .narrow #right-pane { display: none; margin-left: 0; }
    .narrow #body.reading #up-next { display: none; }
    .narrow #body.reading #right-pane { display: block; }

    .short #timeline { height: 3; padding: 0 2; }
    .short #now-playing { height: 5; padding: 0 2 0 1; margin: 0 1; }
    .short #event-log.expanded { height: 6; }
    .short #why-panel, .short #memory-input { padding: 0 1; }
    .compact-review #profile-rules { height: 3; }
    .compact-review #review-scroll { max-height: 3; }
    .compact-review #review-scroll.review { max-height: 55%; }
    .compact-review #memory-notice { max-height: 2; }
    .compact-review #review-scroll.with-notice { max-height: 1; }
    .compact-review #review-scroll.review.with-notice { max-height: 4; }
    .compact-review #preference-actions { height: 1; }
    .compact-review #preference-actions Button { height: 1; border: none; }

    #command-bar {
        height: 1;
        background: $surface;
        color: $foreground;
    }
    """

    BINDINGS = [
        Binding("/", "focus_prompt", "Prompt", show=False, priority=True),
        Binding("n", "new_prompt", "New", show=False, priority=True),
        # Play and seek must be dispatched in order even in one terminal read.
        Binding("space", "play", "Play", key_display="Space", priority=True),
        Binding("p", "play", "Play", show=False, priority=True),
        Binding("left", "seek_backward", "Back 10s", show=False, priority=True),
        Binding("right", "seek_forward", "Forward 10s", show=False, priority=True),
        Binding("up", "volume_up", "Volume up", show=False, priority=True),
        Binding("down", "volume_down", "Volume down", show=False, priority=True),
        Binding("x", "stop_playback", "Stop", show=False),
        Binding(">", "next_track", "Next", key_display=">"),
        Binding("<", "previous_track", "Prev", key_display="<"),
        Binding("s", "skip", "Skip"),
        Binding("l", "like", "Like"),
        Binding("u", "dislike", "Dislike", show=False),
        Binding("h", "disliked_tracks", "Disliked tracks", show=False),
        Binding("m", "cycle_playback_mode", "Mode"),
        Binding("ctrl+l", "history", "History", key_display="Ctrl+L", show=False, priority=True),
        Binding("d", "privacy", "Data & Privacy", key_display="d", show=False),
        Binding("c", "setup", "Setup", key_display="c", show=False),
        Binding("ctrl+o", "toggle_memory", "Memory", key_display="Ctrl+O", show=False, priority=True),
        Binding("shift+m", "toggle_memory", "Memory", key_display="M", show=False, priority=True),
        Binding("ctrl+p", "memory_profile", "Memory profile", show=False, priority=True),
        Binding("ctrl+g", "memory_suggestions", "Memory suggestions", show=False, priority=True),
        Binding("g", "generate_suggestions", "Generate with AI", show=False),
        Binding("shift+p", "memory_profile", "Profile", key_display="P", show=False),
        Binding("shift+g", "memory_suggestions", "Suggestions", key_display="G", show=False),
        Binding("j", "next_memory_suggestion", "Next suggestion", show=False),
        Binding("k", "previous_memory_suggestion", "Previous suggestion", show=False),
        Binding("t", "cycle_theme", "Theme"),
        Binding("i", "ai_assist", "AI Assist", show=False),
        Binding("?", "toggle_help", "Help", key_display="?"),
        Binding("e", "toggle_events", "Events", show=False),
        Binding("v", "no_vocals", "No vocals", show=False),
        Binding("a", "codex_audit", "Audit", show=False),
        Binding("r", "codex_rerank", "Rerank", show=False),
        Binding("+", "too_loud", "Quieter", show=False),
        Binding("-", "too_slow", "More energy", show=False),
        Binding("w", "why", "Why", show=False),
        Binding("escape", "blur_prompt", "Done", show=False),
        Binding("ctrl+q", "quit", "Quit", show=False, priority=True),
        Binding("q", "quit", "Quit", show=False),
    ]

    def __init__(self, prompt: str | None = None) -> None:
        super().__init__()
        self.initial_prompt = prompt
        self.store: TonepathStore | None = None
        self.runner: SessionRunner | None = None
        self.playback: PlaybackController | None = None
        self.playback_status = "Ready"
        self.playback_timer: Any | None = None
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.playback_generation = 0
        self.pending_seek_sec = 0.0
        self.playback_state_busy = False
        self.playback_poll_failures = 0
        self.reaction_preview_track_id: int | None = None
        self.model_runtime_ready = False
        self.library_status: LibraryStatus | None = None
        self.readiness = "Needs setup"
        self.readiness_action = "Run `uv run tonepath setup --preset private`."
        self.intent_note: str | None = None
        self.playback_mode = PLAYBACK_MODES[0]
        self.events_expanded = False
        self.focus_before_events: Widget | None = None
        self.right_panel = "why"
        self.memory_draft = ""
        self.memory_busy = False
        self.memory_worker_kind: str | None = None
        self.memory_status_message = ""
        self.memory_status_panel = ""
        self.memory_suggestions: list[dict[str, object]] = []
        self.selected_memory_suggestion_index = 0
        self.selected_profile_rule_id: int | None = None
        self.displayed_rules: dict[int, ProfileRule] = {}
        self.request_worker: Worker[RequestWorkerResult] | None = None
        self.request_pending_prompt: str | None = None
        self.pending_preferences: PreferenceSnapshot | None = None
        self.request_prompt_interacted = False
        self.request_status_message = ""
        self.setup_prepare_busy = False
        self.setup_prepare_status = ""
        self.auto_setup_needed = should_auto_open_setup()
        self.pulse_tick = 0
        self.theme_key = normalize_theme(config.load_config().ui.theme)
        self.palette = PALETTE_BY_KEY[self.theme_key]

    def compose(self) -> ComposeResult:
        """Compose the terminal product surface with Textual built-ins."""

        yield Static("", id="status-bar")
        yield Input(placeholder=PROMPT_PLACEHOLDER, id="prompt-input")
        yield Static("", id="timeline")
        yield Static("", id="now-playing")
        with Horizontal(id="body"):
            with Vertical(id="up-next"):
                yield Static("", id="queue-heading")
                yield PlayerQueue(id="queue", show_header=False, show_cursor=False, cell_padding=0)
            with Vertical(id="right-pane"):
                yield Static("", id="why-heading")
                with VerticalScroll(id="why-panel"):
                    yield Static("", id="why-text")
                yield MemoryEditor(
                    "",
                    id="memory-input",
                    soft_wrap=True,
                    show_line_numbers=False,
                    placeholder="Write a private note, rant, monologue, or listening context... / 可以写吐槽、独白、心情和偏好",
                )
                with VerticalScroll(id="profile-scroll"):
                    yield Static("", id="memory-profile")
                yield SuggestionTable(id="memory-suggestions")
                yield PreferenceTable(id="profile-rules")
                with VerticalScroll(id="review-scroll", can_focus=False):
                    yield Static("", id="preference-detail")
                yield Static("", id="memory-notice")
                yield Static("", id="memory-links")
                with Horizontal(id="preference-actions"):
                    yield Button("Apply", id="apply-suggestion")
                    yield Button("Dismiss", id="dismiss-suggestion")
                    yield Button("Remove...", id="remove-preference")
        with Vertical(id="event-log"):
            yield Static("", id="event-summary")
            yield RichLog(wrap=True, markup=False)
        yield Static("", id="command-bar")

    def on_mount(self) -> None:
        """Load local state and render the first session view."""

        self.store = TonepathStore()
        self.install_themes()
        self.theme = self.theme_key
        self.apply_panel_titles()
        self.update_layout_classes()
        suggestions = self.query_one("#memory-suggestions", DataTable)
        suggestions.show_header = False
        suggestions.cursor_type = "row"
        rules = self.query_one("#profile-rules", DataTable)
        rules.show_header = False
        rules.cursor_type = "row"
        self.show_right_panel()

        self.model_runtime_ready = model_runtime_status().ready
        self.refresh_readiness()
        if self.auto_setup_needed:
            self.show_empty_library()
            self.push_setup_screen(first_run=True)
            return
        if self.library_count() == 0:
            self.show_empty_library()
            return

        self.playback = PlaybackController(self.store)
        if readiness_blocks_session(self.readiness):
            self.log_event(f"Library is not ready: {self.readiness}. {self.readiness_action}")
        elif self.readiness == "Partially ready":
            self.log_event(self.readiness_action)
        elif not self.model_runtime_ready:
            self.log_event("Better vocalness is available after `uv run tonepath models setup essentia-tf`.")
        if self.initial_prompt is None:
            self.render_intake()
            self.log_event("Type a listening goal, then press Enter.")
            self.query_one("#prompt-input", Input).focus()
            return
        self.query_one("#prompt-input", Input).value = self.initial_prompt
        self.start_request_planning(self.initial_prompt, initial=True)

    def update_layout_classes(self) -> None:
        """Stack the queue and tools when a readable second column won't fit."""

        self.layout_size = self.size
        # RichLog wraps at write time, even while collapsed with zero content width.
        self.query_one("#event-log RichLog", RichLog).min_width = max(1, self.size.width - 6)
        self.default_screen.set_class(self.size.width < 104, "narrow")
        self.default_screen.set_class(self.size.height < 30, "short")
        self.default_screen.set_class(self.size.height < 34, "compact-review")

    def on_resize(self, event: events.Resize) -> None:
        """Reflow only the presentation, without restarting playback or editing drafts."""

        if self.store is not None and event.size != self.layout_size:
            self.call_after_refresh(self.reflow_player)

    def reflow_player(self) -> None:
        """Recalculate text budgets after Textual has accepted the terminal size."""

        self.update_layout_classes()
        self.query_one("#status-bar", Static).update(self.status_renderable())
        self.query_one("#command-bar", Static).update(self.command_bar_renderable())
        if self.runner is not None:
            self.query_one("#timeline", Static).update(self.timeline_renderable())
            self.query_one("#now-playing", Static).update(self.now_playing_renderable())
        if self.right_panel in {"memory_suggestions", "memory_profile"}:
            self.call_after_refresh(self.refresh_right_panel)

    def on_unmount(self) -> None:
        """Close local storage when the terminal app exits."""

        if self.playback is not None:
            self.playback.stop_current()
        if self.store is not None:
            self.store.close()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Let tools own their keys and require editor focus to submit a private note."""

        if self.tool_screen_is_open():
            return action in {"quit", "focus_next", "focus_previous"}
        if action == "play" and isinstance(self.focused, (Input, TextArea, Button)):
            return False
        if action in {"focus_prompt", "new_prompt"} and isinstance(self.focused, (Input, TextArea)):
            return False
        return super().check_action(action, parameters)

    @on(events.DescendantFocus)
    @on(events.DescendantBlur)
    def refresh_focus_commands(self) -> None:
        """Keep shortcuts in sync when focus moves by keyboard or mouse."""

        if not self.tool_screen_is_open():
            self.query_one("#command-bar", Static).update(self.command_bar_renderable())

    def action_quit(self) -> None:
        """Stop local playback before exiting the TUI."""

        if self.playback is not None:
            self.playback.stop_current()
        self.exit()

    def action_blur_prompt(self) -> None:
        """Leave the editor or close the current view without clearing drafts."""

        prompt_input = self.query_one("#prompt-input", Input)
        if prompt_input.has_focus:
            prompt_input.blur()
        elif self.events_expanded:
            self.action_toggle_events()
        elif self.right_panel != "why":
            self.right_panel = "why"
            self.show_reading_panel()

    def action_skip(self) -> None:
        """Skip the current candidate and refresh upcoming recommendations."""

        if self.runner is None:
            self.log_event("Enter a listening goal first.")
            return
        self.apply_feedback("skip")

    def finish_skip(self) -> None:
        """Follow a committed skip without starting playback from a paused path."""

        if self.runner is None:
            return
        candidate = self.runner.current()
        if self.playback_status == "Playing" and candidate is not None:
            self.start_current_playback(mark_previous_skipped=True)
            return
        self.stop_before_track_change(skipped=True)
        if candidate is None:
            self.playback_status = "Finished"
        self.refresh_session_view()

    def stop_before_track_change(self, *, skipped: bool = False) -> None:
        """Release the old track when navigation does not start a replacement."""

        if self.playback is not None:
            self.playback.stop_current(mark_skipped=skipped)
        self.playback_generation += 1
        self.playback_state_busy = False
        self.playback_status = "Ready"
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.pulse_tick = 0

    def action_next_track(self) -> None:
        """Move to the next candidate without recording negative feedback."""

        self.navigate_track(1)

    def action_previous_track(self) -> None:
        """Move to the previous candidate without recording feedback."""

        self.navigate_track(-1)

    def navigate_track(self, direction: int) -> None:
        """Move through the current queue without changing recommendation feedback."""

        if self.runner is None:
            self.log_event("Enter a listening goal first.")
            return
        was_playing = self.playback_status == "Playing"
        target = self.runner.current_index + direction
        bypassed = self.runner.move_to_available(target, direction)
        if bypassed is None:
            if 0 <= target < len(self.runner.queue):
                self.log_event("Tracks unavailable. Reconnect the drive or restore access.")
            else:
                self.log_event("No next track." if direction > 0 else "No previous track.")
            return
        if not was_playing:
            self.stop_before_track_change()
        candidate = self.runner.current()
        if candidate is None:
            self.playback_status = "No tracks"
            self.refresh_session_view()
            return
        label = fallback_track_label(candidate.track.title, candidate.track.path.name)
        if was_playing:
            self.start_current_playback(bypassed=bypassed)
            return
        notice = f"{bypassed} unavailable. " if bypassed else ""
        self.log_event(f"{notice}Moved to {'next' if direction > 0 else 'previous'} track without feedback: {label}")
        self.refresh_session_view()

    def action_play(self) -> None:
        """Start, pause, or resume playback for the current candidate."""

        if self.runner is None:
            self.log_event("Enter a listening goal first.")
            self.query_one("#prompt-input", Input).focus()
            return
        if self.playback is not None and self.playback_status in {"Playing", "Paused"}:
            try:
                if self.playback_status == "Playing":
                    self.playback.pause()
                    paused = True
                else:
                    self.playback.resume()
                    paused = False
            except RuntimeError as exc:
                self.handle_playback_control_error(exc)
                return
            self.playback_status = "Paused" if paused else "Playing"
            self.live_playback_state = PlaybackState(
                True,
                paused,
                self.live_playback_state.position_sec,
                self.live_playback_state.duration_sec,
                self.live_playback_state.volume,
            )
            self.log_event("Paused playback." if paused else "Resumed playback.")
            self.refresh_session_view()
            return
        start = 0 if self.playback_status == "Finished" else self.runner.current_index
        if self.playback_mode in {"Continue Path", "Repeat Path"} or self.playback_status == "Finished":
            self.play_available(start)
        else:
            self.start_current_playback()

    def action_seek_backward(self) -> None:
        """Seek backward ten seconds when the player surface has focus."""

        if self.forward_directional_key("left"):
            return
        self.seek_playback(-10.0)

    def action_seek_forward(self) -> None:
        """Seek forward ten seconds when the player surface has focus."""

        if self.forward_directional_key("right"):
            return
        self.seek_playback(10.0)

    def seek_playback(self, seconds: float) -> None:
        """Seek managed playback without changing queue or feedback state."""

        if self.playback is None or self.playback_status not in {"Playing", "Paused"}:
            self.log_event("Start playback before seeking.")
            return
        # mpv accepts IPC before it has a media timeline. Keep only the net offset.
        if self.live_playback_state.position_sec is None:
            self.pending_seek_sec += seconds
            if self.pending_seek_sec:
                self.log_event(f"Loading track · seek {self.pending_seek_sec:+g}s when ready.")
            else:
                self.log_event("Pending seek cancelled.")
            return
        try:
            self.playback.seek_relative(seconds)
        except MpvCommandError as exc:
            self.log_event(f"Could not seek: {exc.error}.")
            return
        except RuntimeError as exc:
            self.handle_playback_control_error(exc)
            return
        try:
            self.live_playback_state = self.playback.state()
        except RuntimeError as exc:
            self.handle_playback_control_error(exc)
            return
        direction = "forward" if seconds > 0 else "back"
        self.log_event(f"Sought {direction} {abs(int(seconds))} seconds.")
        self.refresh_session_view()

    def action_volume_up(self) -> None:
        """Raise managed playback volume by five percent."""

        if self.forward_directional_key("up"):
            return
        self.adjust_playback_volume(5.0)

    def action_volume_down(self) -> None:
        """Lower managed playback volume by five percent."""

        if self.forward_directional_key("down"):
            return
        self.adjust_playback_volume(-5.0)

    def adjust_playback_volume(self, delta: float) -> None:
        """Adjust managed playback volume without changing queue state."""

        if self.playback is None or self.playback_status not in {"Playing", "Paused"}:
            self.log_event("Start playback before changing volume.")
            return
        try:
            volume = self.playback.adjust_volume(delta)
        except RuntimeError as exc:
            self.handle_playback_control_error(exc)
            return
        self.live_playback_state = PlaybackState(
            True,
            self.playback_status == "Paused",
            self.live_playback_state.position_sec,
            self.live_playback_state.duration_sec,
            volume,
        )
        self.log_event(f"Volume: {volume:.0f}%.")
        self.refresh_session_view()

    def forward_directional_key(self, direction: str) -> bool:
        """Route player arrow keys to the focused editor or preference table."""

        focused = self.focused
        if isinstance(focused, Input):
            if direction == "left":
                focused.action_cursor_left()
            elif direction == "right":
                focused.action_cursor_right()
            return True
        if isinstance(focused, TextArea):
            getattr(focused, f"action_cursor_{direction}")()
            return True
        if focused is not None and focused.id == "profile-scroll":
            if direction == "up":
                focused.scroll_up(animate=False)
            elif direction == "down":
                focused.scroll_down(animate=False)
            return True
        if isinstance(focused, DataTable) and focused.id in {"memory-suggestions", "profile-rules"}:
            if direction in {"up", "down"}:
                getattr(focused, f"action_cursor_{direction}")()
            return True
        return False

    def handle_playback_control_error(self, exc: RuntimeError) -> None:
        """Stop playback that can no longer be controlled and report why."""

        stopped = self.playback is not None and self.playback.stop_current()
        self.playback_generation += 1
        self.playback_state_busy = False
        self.playback_poll_failures = 0
        self.playback_status = "Stopped"
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.log_event(f"Playback control failed; stopped mpv: {exc}" if stopped else EXTERNAL_STOP_MESSAGE)
        self.refresh_session_view()

    def action_stop_playback(self) -> None:
        """Stop active playback without exiting the TUI."""

        self.pending_seek_sec = 0.0
        if self.playback is None:
            self.log_event("No playback controller.")
            return
        try:
            stopped = self.playback.stop_current(include_recorded=True)
        except PlaybackControlError as exc:
            self.log_event(str(exc))
            return
        if not stopped and self.playback_status in {"Finished", "Track ended"}:
            self.log_event("Playback has already ended.")
            return
        self.playback_generation += 1
        self.playback_state_busy = False
        self.playback_poll_failures = 0
        self.playback_status = "Stopped"
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.pulse_tick = 0
        self.log_event("Stopped playback." if stopped else "No active Tonepath playback.")
        self.refresh_session_view()

    def action_cycle_playback_mode(self) -> None:
        """Cycle between manual, path, and repeat playback modes."""

        index = PLAYBACK_MODES.index(self.playback_mode)
        self.playback_mode = PLAYBACK_MODES[(index + 1) % len(PLAYBACK_MODES)]
        self.log_event(f"Playback mode: {self.playback_mode}.")
        self.refresh_session_view()

    def action_cycle_theme(self) -> None:
        """Cycle the TUI visual theme and persist the explicit user choice."""

        self.theme_key = next_theme(self.theme_key)
        self.palette = PALETTE_BY_KEY[self.theme_key]
        self.theme = self.theme_key
        settings = config.load_config()
        config.write_config(
            config.TonepathConfig(
                music_dirs=settings.music_dirs,
                data_dir=settings.data_dir,
                player=settings.player,
                network_mode=settings.network_mode,
                privacy=settings.privacy,
                models=settings.models,
                experience=settings.experience,
                ui=config.UiConfig(theme=self.theme_key),
                llm=settings.llm,
            )
        )
        self.log_event(f"Theme: {self.palette.label}.")
        self.refresh_session_view()

    def action_toggle_help(self) -> None:
        """Toggle the right panel between explanation and key help."""

        if self.right_panel == "memory":
            self.sync_memory_draft()
        self.right_panel = "why" if self.right_panel == "help" else "help"
        self.show_reading_panel()

    def action_ai_assist(self) -> None:
        """Show local AI Assist status without changing config or calling a model."""

        if self.right_panel == "memory":
            self.sync_memory_draft()
        self.right_panel = "why" if self.right_panel == "ai_assist" else "ai_assist"
        self.show_reading_panel()

    def show_reading_panel(self) -> None:
        """Put scrolling keys on the visible text and return them to the queue on close."""

        self.refresh_right_panel()
        panel = self.query_one("#why-panel", VerticalScroll)
        panel.scroll_home(animate=False)
        if self.right_panel == "why":
            self.query_one("#queue", DataTable).focus()
        else:
            panel.focus()

    def action_toggle_memory(self) -> None:
        """Toggle the private memory notes panel without losing its draft."""

        if self.right_panel == "memory":
            self.sync_memory_draft()
            self.set_focus(self.query_one("#queue", DataTable))
            self.right_panel = "why"
        else:
            self.right_panel = "memory"
            self.memory_status_panel = ""
        self.refresh_session_view()
        if self.right_panel == "memory":
            # Widget.focus() defers the change, so buffered typing can reach the player.
            self.set_focus(self.query_one("#memory-input", TextArea))

    def action_history(self) -> None:
        """Open listening history without changing the active player state."""

        if self.store is None:
            self.log_event("Local store is unavailable.")
            return
        self.push_screen(HistoryScreen(self.store), self.on_history_loaded)

    def action_disliked_tracks(self) -> None:
        """Open the reversible list of tracks hidden by explicit dislikes."""

        if self.store is None:
            self.log_event("Local store is unavailable.")
            return
        self.push_screen(DislikedTracksScreen(self.store))

    def action_privacy(self) -> None:
        """Open the local Data & Privacy browser outside text input focus."""

        self.push_screen(PrivacyScreen())

    def action_setup(self) -> None:
        """Open setup outside text input focus without changing the current path."""

        if self.setup_prepare_busy:
            self.log_event("Library preparation is already running. Wait for it to finish before changing setup.")
            return
        self.push_setup_screen(first_run=not config.config_path().exists())

    def tool_screen_is_open(self) -> bool:
        """Return whether a full-screen tool is already above the player."""

        return len(self.screen_stack) > 1

    def push_setup_screen(self, *, first_run: bool) -> None:
        """Open the guided setup screen with current non-secret runtime state."""

        if self.right_panel == "memory":
            self.sync_memory_draft()
        runtime = model_runtime_status()
        model_ready = bool(runtime.ready) and bool(getattr(runtime, "affect_ready", runtime.ready))
        self.push_screen(
            SetupScreen(
                config.load_config(),
                first_run=first_run,
                model_ready=model_ready,
            ),
            self.on_setup_complete,
        )

    def on_setup_complete(self, outcome: SetupOutcome | None) -> None:
        """Persist confirmed setup and optionally start background preparation."""

        if outcome is None:
            self.log_event("Setup closed without saving changes.")
            self.refresh_session_view()
            return
        try:
            config.write_config(outcome.settings)
        except OSError as exc:
            self.log_event(f"Could not save setup: {exc}")
            self.refresh_session_view()
            return
        if not outcome.settings.privacy.store_play_history and self.store is not None:
            self.store.delete_app_state("current_session_id")
            if self.runner is not None:
                self.runner.session_id = None
        self.log_event(f"Setup saved: {outcome.settings.experience.mode.title()} experience.")
        self.refresh_readiness()
        if not outcome.prepare_requested:
            if self.runner is None and self.library_count() == 0:
                self.show_empty_library()
            else:
                self.refresh_session_view()
            return
        self.start_setup_preparation(outcome)

    def start_setup_preparation(self, outcome: SetupOutcome) -> None:
        """Run one confirmed library preparation task outside the Textual event loop."""

        if self.setup_prepare_busy:
            self.log_event("Library preparation is already running.")
            return
        self.setup_prepare_busy = True
        self.setup_prepare_status = "Preparing library in background; playback and the current queue continue."
        self.log_event(self.setup_prepare_status)
        self.refresh_session_view()
        options = PreparationOptions(
            paths=outcome.settings.expanded_music_dirs(),
            mode=outcome.settings.models.mode,
            setup_models=outcome.setup_models,
        )
        self.run_worker(
            partial(self.setup_preparation_job, options),
            name="setup-prepare",
            group="setup-prepare",
            description=self.setup_prepare_status,
            exit_on_error=False,
            exclusive=True,
            thread=True,
        )

    def setup_preparation_job(self, options: PreparationOptions) -> PreparationResult:
        """Run shared preparation and forward stage messages to the TUI thread."""

        return tonepath_preparation.run_preparation(
            options,
            on_event=lambda event: self.call_from_thread(self.on_setup_preparation_event, event),
        )

    def on_setup_preparation_event(self, event: PreparationEvent) -> None:
        """Show one background preparation stage without modifying the current queue."""

        self.setup_prepare_status = event.message
        self.log_event(event.message)
        if self.runner is None:
            self.render_intake()
        else:
            self.query_one("#status-bar", Static).update(self.status_renderable())

    def on_privacy_data_deleted(self, event: PrivacyDataDeleted) -> None:
        """Reconcile in-memory player state with components actually deleted."""

        result = event.result
        changed = set(result.changed_categories)
        memory_cleared = category_delete_completed(result, "memory")
        personalization_cleared = category_delete_completed(result, "personalization")
        if memory_cleared:
            self.memory_draft = ""
            self.memory_status_message = "Memory was deleted from Tonepath active storage."
            self.memory_status_panel = ""
            self.query_one("#memory-input", TextArea).load_text("")
            if self.right_panel in {"memory", "memory_profile"}:
                self.right_panel = "why"
        preferences_erased = database_records_cleared(result, "personalization")
        if preferences_erased and self.pending_preferences is not None and self.store is not None:
            self.pending_preferences = self.pending_preferences.after_reset(self.store.preference_generation())
        if personalization_cleared:
            self.memory_suggestions = []
            self.selected_memory_suggestion_index = 0
            if self.right_panel == "memory_suggestions":
                self.right_panel = "why"
        if database_records_cleared(result, "history"):
            self.cancel_request_planning()
            if self.playback is not None:
                self.playback.stop_current()
            self.playback_generation += 1
            self.playback_state_busy = False
            self.playback_poll_failures = 0
            self.live_playback_state = PlaybackState(False, False, None, None, None)
            self.runner = None
            self.intent_note = None
            self.request_status_message = "Listening History was deleted. Enter a new Request to create a path."
            self.playback_status = "Ready"
            self.pulse_tick = 0
            self.right_panel = "why"
            prompt_input = self.query_one("#prompt-input", Input)
            prompt_input.value = ""
            prompt_input.blur()
            self.render_intake()
            self.log_event("Listening History deleted; playback stopped and the current queue was cleared.")
        elif changed or memory_cleared or personalization_cleared or preferences_erased:
            affected = changed | {
                category
                for category, completed in (
                    ("memory", memory_cleared),
                    ("personalization", personalization_cleared),
                )
                if completed
            }
            if preferences_erased and self.runner is not None:
                self.refresh_session_view()
            else:
                self.refresh_right_panel()
                self.query_one("#command-bar", Static).update(self.command_bar_renderable())
            self.log_event(
                f"Privacy deletion updated {', '.join(sorted(affected))}. Current queue is unchanged."
            )

    def on_history_loaded(
        self,
        result: HistoryLoadResult | HistoryRerunRequest | None,
    ) -> None:
        """Handle an exact history load or a fresh run of its original request."""

        if result is None:
            return
        self.cancel_request_planning()
        if isinstance(result, HistoryRerunRequest):
            self.start_request_planning(
                result.prompt,
                history_source_session_id=result.source_session_id,
            )
            return
        if self.playback is not None:
            self.playback.stop_current()
        self.runner = result.runner
        self.intent_note = None
        self.playback = self.playback or PlaybackController(self.store)
        self.playback_status = "Ready"
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.pulse_tick = 0
        self.right_panel = "why"
        prompt_input = self.query_one("#prompt-input", Input)
        prompt_input.value = self.runner.active_plan().request.prompt
        self.set_focus(self.query_one("#queue", DataTable))
        for item in result.omitted:
            label = item.title or item.path.name
            self.log_event(f"History omitted {item.status} file: {label}")
        if result.omitted:
            self.log_event(f"Loaded partial path; skipped {len(result.omitted)} missing or changed. Press Space to play.")
        elif result.unverified:
            self.log_event("Loaded saved path by filename; recordings unverified. Press Space to play.")
        else:
            self.log_event(f"Loaded exact history path from session {result.source_session_id}. Press Space to play.")
        self.refresh_session_view()

    def action_save_memory(self) -> None:
        """Save the current memory draft to the local memory log only."""

        if self.save_memory_draft():
            self.report_memory("memory", "Memory saved locally. No AI used. Profile unchanged.")

    def action_save_and_learn_memory(self) -> None:
        """Save the current memory draft and consolidate new logs with explicit AI Assist."""

        if self.memory_busy:
            self.show_memory_task_busy("memory")
            return
        has_draft = bool(self.query_one("#memory-input", TextArea).text.strip())
        if has_draft and not self.save_memory_draft():
            return
        self.start_memory_worker("consolidate", saved=has_draft)

    def action_memory_profile(self) -> None:
        """Show the consolidated memory profile without clearing the memory draft."""

        if self.tool_screen_is_open():
            return
        self.sync_memory_draft()
        self.right_panel = "memory_profile"
        self.memory_status_panel = ""
        self.refresh_session_view()
        profile = self.query_one("#profile-scroll", VerticalScroll)
        profile.scroll_home(animate=False)
        self.set_focus(self.query_one("#profile-rules", DataTable) if self.displayed_rules else profile)

    def action_memory_suggestions(self) -> None:
        """Open local suggestions without sending any text."""

        if self.tool_screen_is_open():
            return
        self.sync_memory_draft()
        self.memory_status_panel = ""
        self.load_memory_suggestions()
        self.right_panel = "memory_suggestions"
        self.refresh_session_view()
        self.set_focus(self.query_one("#memory-suggestions", DataTable))

    def action_generate_suggestions(self) -> None:
        """Generate memory-derived profile suggestions without applying them."""

        if self.tool_screen_is_open() or self.right_panel != "memory_suggestions":
            return
        if self.focused is not self.query_one("#memory-suggestions", DataTable):
            return
        if self.memory_busy:
            self.show_memory_task_busy("memory_suggestions")
            return
        self.start_memory_worker("suggestions")

    def report_memory(self, panel: str, message: str) -> None:
        """Keep the result in Events, but only show inline feedback where it belongs."""

        self.memory_status_panel = panel
        self.memory_status_message = message
        self.log_event(message)
        self.refresh_memory_notice()

    def start_memory_worker(self, kind: str, *, saved: bool = False) -> None:
        """Start one background memory task without blocking playback controls."""

        learning = kind == "consolidate"
        panel = "memory" if learning else "memory_suggestions"
        prefix = "Note saved locally. " if saved else ""
        if not self.llm_ready(config.load_config()):
            self.report_memory(panel, prefix + "AI Assist is not ready. Esc, then i for setup.")
            return
        if self.store is None:
            self.report_memory(panel, prefix + "Local store is unavailable.")
            return
        self.memory_busy = True
        self.memory_worker_kind = kind
        action = "Updating profile" if learning else "Generating suggestions"
        self.report_memory(panel, f"{prefix}{action} with AI in the background…")
        self.run_worker(
            self.consolidate_memory_job if learning else self.memory_suggestions_job,
            name=f"memory-{kind}",
            group="memory",
            description=self.memory_status_message,
            exit_on_error=False,
            exclusive=True,
            thread=True,
        )

    def show_memory_task_busy(self, panel: str) -> None:
        """Tell the user an existing memory task is still running."""

        self.report_memory(panel, "Memory task already running. No new task started.")

    def consolidate_memory_job(self) -> str:
        """Build evidence and consolidate memory profile off the TUI thread."""

        store = TonepathStore()
        try:
            evidence = build_memory_evidence(store)
            new_logs = evidence.get("new_memory_logs", [])
            if not isinstance(new_logs, list) or not new_logs:
                return "No new saved notes to summarize."
            write_memory_evidence(evidence)
            profile_markdown = consolidate_memory_with_llm(evidence)
            save_consolidated_memory_profile(store, evidence, profile_markdown)
            return "Memory profile updated. Ctrl+P to read it. Preferences unchanged."
        finally:
            store.close()

    def memory_suggestions_job(self) -> str:
        """Generate pending memory suggestions off the TUI thread."""

        store = TonepathStore()
        try:
            evidence = build_memory_evidence(store)
            write_memory_evidence(evidence)
            suggestions = memory_suggestions_from_llm(evidence)
            save_suggestions(evidence, suggestions, source="memory-llm")
            if not suggestions:
                return "AI returned no new suggestions. Preferences unchanged."
            return "Suggestions ready. Nothing applied."
        finally:
            store.close()

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        """Apply completed request or memory work on the TUI thread."""

        worker = event.worker
        terminal_states = {WorkerState.SUCCESS, WorkerState.ERROR, WorkerState.CANCELLED}
        if event.state not in terminal_states:
            return
        if worker.group == "request":
            self.finish_request_worker(worker, event.state)
            return
        if worker.group == "playback-state":
            self.finish_playback_state_worker(worker, event.state)
            return
        if worker.group == "setup-prepare":
            self.finish_setup_preparation_worker(worker, event.state)
            return
        if worker.group != "memory":
            return
        learning = self.memory_worker_kind == "consolidate"
        panel = "memory" if learning else "memory_suggestions"
        self.memory_busy = False
        self.memory_worker_kind = None
        if event.state == WorkerState.SUCCESS:
            message = worker.result
            if not learning:
                self.load_memory_suggestions()
        elif event.state == WorkerState.ERROR:
            action = "Profile update" if learning else "Suggestion generation"
            retry = "Ctrl+Enter" if learning else "g"
            message = f"{action} failed. Saved notes kept. Retry: {retry}. {worker.error}"
        else:
            message = "Memory task cancelled. Saved notes kept."
        self.report_memory(panel, message)
        if self.right_panel in {panel, "memory_profile"}:
            self.refresh_right_panel()

    def finish_setup_preparation_worker(self, worker: Worker[Any], state: WorkerState) -> None:
        """Apply completed preparation without replacing the active path."""

        self.setup_prepare_busy = False
        if state == WorkerState.SUCCESS:
            if isinstance(worker.result, PreparationResult):
                result = worker.result
                self.model_runtime_ready = result.runtime_ready
                self.library_status = result.status
                if self.runner is None and result.status.tracks > 0:
                    self.playback_status = "Ready"
                settings = config.load_config()
                self.readiness = readiness_label(result.status, result.runtime_ready, settings)
                self.readiness_action = status_next_action(result.status, result.runtime_ready, settings)
                failure_note = f" {len(result.failures)} file(s) need review." if result.failures else ""
                self.setup_prepare_status = f"Library preparation finished: {self.readiness}.{failure_note}"
            else:
                self.setup_prepare_status = (
                    "Library preparation returned an unreadable result. Retry with `uv run tonepath prepare`."
                )
        elif state == WorkerState.ERROR:
            self.setup_prepare_status = (
                f"Library preparation failed: {worker.error}. Retry with `uv run tonepath prepare`."
            )
        else:
            self.setup_prepare_status = "Library preparation was cancelled. Retry with `uv run tonepath prepare`."
        self.log_event(self.setup_prepare_status)
        if self.runner is None and self.library_count() == 0:
            self.show_empty_library()
        else:
            self.refresh_session_view()

    def action_next_memory_suggestion(self) -> None:
        """Move down in the memory suggestion list."""

        if self.right_panel != "memory_suggestions":
            return
        items = self.memory_suggestions
        if not items:
            return
        self.selected_memory_suggestion_index = min(self.selected_memory_suggestion_index + 1, len(items) - 1)
        self.refresh_memory_suggestions()

    def action_previous_memory_suggestion(self) -> None:
        """Move up in the memory suggestion list."""

        if self.right_panel != "memory_suggestions":
            return
        items = self.memory_suggestions
        if not items:
            return
        self.selected_memory_suggestion_index = max(self.selected_memory_suggestion_index - 1, 0)
        self.refresh_memory_suggestions()

    def action_apply_memory_suggestion(self) -> None:
        """Apply the selected memory-derived suggestion for future requests only."""

        if self.right_panel != "memory_suggestions" or self.store is None or self.tool_screen_is_open():
            return
        if not self.memory_suggestions:
            self.report_memory("memory_suggestions", "No pending suggestions. Press g to generate with AI.")
            return
        item = self.memory_suggestions[self.selected_memory_suggestion_index]
        try:
            result = apply_suggestion_group(self.store, str(item["group_id"]))
            count = len(result["applied"])
            noun = "change" if count == 1 else "changes"
            message = (
                f"Applied {count} {noun} for future requests. Ctrl+P to review."
                if count else "Already active. No preferences changed."
            )
        except RuntimeError as exc:
            message = f"{exc} Please review the refreshed list."
        self.load_memory_suggestions()
        self.report_memory("memory_suggestions", message)
        self.refresh_right_panel()
        self.set_focus(self.query_one("#memory-suggestions", DataTable))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Keep preference controls local to the visible review panel."""

        if self.tool_screen_is_open():
            return
        if event.button.id == "apply-suggestion":
            self.action_apply_memory_suggestion()
        elif event.button.id == "dismiss-suggestion" and self.right_panel == "memory_suggestions":
            items = self.memory_suggestions
            if not items:
                return
            item = items[min(self.selected_memory_suggestion_index, len(items) - 1)]
            try:
                dismiss_suggestion_group(str(item["group_id"]))
                message = "Dismissed for this batch. Preferences unchanged."
            except (RuntimeError, OSError, ValueError) as exc:
                message = f"Could not dismiss: {exc}"
            self.load_memory_suggestions()
            self.report_memory("memory_suggestions", message)
            self.refresh_right_panel()
            self.set_focus(self.query_one("#memory-suggestions", DataTable))
        elif event.button.id == "remove-preference" and self.right_panel == "memory_profile" and self.store is not None:
            rule = self.displayed_rules.get(self.selected_profile_rule_id)
            if rule is None:
                return
            payload = active_rule_payload(rule)
            description = (
                f"{preference_scope(payload['scope'])} · {preference_source(rule.source)}\n"
                f"{preference_effect(payload)}"
            )
            self.push_screen(RemovePreferenceModal(description), partial(self.on_preference_removal, rule))

    def on_preference_removal(self, rule: ProfileRule, confirmed: bool | None) -> None:
        """Remove only the confirmed rule without touching the loaded session."""

        if not confirmed or self.store is None:
            return
        try:
            removed = self.store.delete_profile_rule(rule)
            message = (
                "Preference removed. The suggestion may reappear for review."
                if removed else "Preference changed or was removed. Review the refreshed list."
            )
        except sqlite3.Error as exc:
            message = f"Could not remove preference: {exc}"
        self.report_memory("memory_profile", message)
        self.refresh_session_view()
        self.set_focus(self.query_one("#profile-rules" if self.displayed_rules else "#profile-scroll"))

    def action_toggle_events(self) -> None:
        """Expand or collapse the event log panel."""

        self.events_expanded = not self.events_expanded
        self.query_one("#event-log").set_class(self.events_expanded, "expanded")
        log = self.query_one("#event-log RichLog", RichLog)
        if self.events_expanded:
            self.focus_before_events = self.focused
            self.set_focus(log)
            self.call_after_refresh(log.scroll_end, animate=False)
        else:
            if log.has_focus:
                # A focusless player would send keys to Request on return from History.
                target = self.focus_before_events
                if target not in self.screen.focus_chain:
                    target = self.query_one("#queue", DataTable)
                self.set_focus(target)
            self.focus_before_events = None
        self.apply_panel_titles()

    def action_focus_prompt(self) -> None:
        """Focus the prompt input bar."""

        if self.request_busy:
            self.request_prompt_interacted = True
        self.set_focus(self.query_one("#prompt-input", Input))

    def action_new_prompt(self) -> None:
        """Start a fresh draft without discarding the loaded path."""

        self.cancel_request_planning()
        prompt_input = self.query_one("#prompt-input", Input)
        prompt_input.value = ""
        self.refresh_session_view()
        self.set_focus(prompt_input)
        self.log_event("New request. Type a listening goal, then press Enter.")

    def action_like(self) -> None:
        """Toggle a stable like for the current track."""

        self.toggle_track_reaction("liked")

    def action_dislike(self) -> None:
        """Toggle a stable dislike for the current track."""

        self.toggle_track_reaction("disliked")

    def action_no_vocals(self) -> None:
        """Apply a no-vocals constraint to upcoming recommendations."""

        self.apply_feedback("no-vocals")

    def action_too_loud(self) -> None:
        """Reduce upcoming energy targets."""

        self.apply_feedback("too-loud")

    def action_too_slow(self) -> None:
        """Raise upcoming energy targets."""

        self.apply_feedback("too-slow")

    def action_why(self) -> None:
        """Toggle the full explanation without displacing the player controls."""

        if self.right_panel == "memory":
            self.sync_memory_draft()
        if self.runner is None:
            self.log_event("Enter a listening goal first.")
            return
        self.right_panel = "why" if self.right_panel == "details" else "details"
        self.show_reading_panel()

    def action_codex_audit(self) -> None:
        """Show the explicit Codex audit command for the active session."""

        if self.runner is None:
            self.log_event("Enter a listening goal first.")
            return
        prompt = self.runner.active_plan().request.prompt
        self.log_event(f"Codex audit: uv run tonepath eval audit {prompt!r} --codex --web --limit 12")

    def action_codex_rerank(self) -> None:
        """Show how to get a Codex rerank recommendation."""

        if self.runner is None:
            self.log_event("Enter a listening goal first.")
            return
        preview = self.latest_codex_preview()
        if preview is None:
            self.log_event("Run Codex audit first; use demote/reject decisions as rerank guidance.")
            return
        for line in preview:
            self.log_event(line)

    def apply_feedback(self, feedback_type: FeedbackType) -> None:
        """Report only committed changes, relative to the queue before any skip."""

        if self.runner is None:
            self.log_event("No active session.")
            return
        start = self.runner.current_index + 1
        before = self.runner.queue[start:]
        try:
            message = self.runner.apply_feedback(feedback_type)
        except (RuntimeError, OSError, ValueError, sqlite3.Error) as exc:
            self.log_event(f"Could not adjust this path: {exc}")
            return
        after = self.runner.queue[start:]
        changes = queue_changes(before, after, start + 1)
        count = len(changes)
        if not after:
            result = "No tracks left"
        elif count:
            result = "1 position changed" if count == 1 else f"{count} positions changed"
        else:
            result = "Same track order"
        log = self.query_one("#event-log RichLog", RichLog)
        if self.runner.session_id is not None and self.runner.store.history_enabled:
            log.write(Text(profile_learning_hint(), style=self.palette.muted))
        for number, (old, new) in changes.items():
            log.write(Text.assemble(
                (f"  {number:02}  ", self.palette.accent), (old, self.palette.muted),
                (" → ", self.palette.accent), (new, self.palette.text),
            ))
        self.log_event(f"{message} · {result} · This path only")
        if feedback_type == "skip":
            self.finish_skip()
        else:
            self.refresh_session_view()
        table = self.query_one("#queue", PlayerQueue)
        table.mark_changes(set(changes), self.runner.current_index + 2, self.palette.accent)

    def toggle_track_reaction(self, reaction: TrackReaction) -> None:
        """Toggle a current-track reaction without rebuilding the active queue."""

        if self.runner is None:
            self.log_event("No active session.")
            return
        try:
            message = self.runner.toggle_track_reaction(reaction)
        except RuntimeError as exc:
            self.log_event(str(exc))
            return
        self.log_event(message)
        self.refresh_session_view()

    def on_reaction_preview_requested(self, message: ReactionPreviewRequested) -> None:
        """Preview one hidden track while preserving the loaded path."""

        if self.store is None:
            return
        screen = self.screen if isinstance(self.screen, DislikedTracksScreen) else None
        track = self.store.get_track(message.track_id, effective_metadata=True)
        if track is None or not file_available(track.path):
            if screen is not None:
                screen.set_preview_status(None, "This track file is no longer available.")
            return
        if self.playback is None:
            self.playback = PlaybackController(self.store)
        if self.reaction_preview_track_id == message.track_id and self.playback_status in {"Playing", "Paused"}:
            try:
                if self.playback_status == "Playing":
                    self.playback.pause()
                    self.playback_status = "Paused"
                else:
                    self.playback.resume()
                    self.playback_status = "Playing"
            except RuntimeError as exc:
                if screen is not None:
                    screen.set_preview_status(None, f"Preview failed: {exc}")
                return
            if screen is not None:
                screen.set_preview_status(
                    message.track_id,
                    "Preview paused." if self.playback_status == "Paused" else "Preview resumed.",
                )
            return
        try:
            self.playback.replace([track.path], session_id=None, track_id=message.track_id)
            self.live_playback_state = self.playback.state()
        except RuntimeError as exc:
            self.reaction_preview_track_id = None
            if screen is not None:
                screen.set_preview_status(None, f"Preview failed: {exc}")
            return
        self.reaction_preview_track_id = message.track_id
        self.pending_seek_sec = 0.0
        self.playback_generation += 1
        self.playback_poll_failures = 0
        self.playback_status = "Playing"
        self.pulse_tick = 0
        self.ensure_playback_polling()
        if screen is not None:
            screen.set_preview_status(message.track_id, f"Previewing {fallback_track_label(track.title, track.path.name)}.")

    def on_reaction_preview_stop_requested(self, _message: ReactionPreviewStopRequested) -> None:
        """Stop a hidden-track preview without discarding the loaded path."""

        self.stop_reaction_preview()

    def on_track_reaction_cleared(self, message: TrackReactionCleared) -> None:
        """Refresh player surfaces after restoring a hidden track."""

        self.log_event(f"Restored {message.label}; future Requests may use it again.")
        self.refresh_session_view()

    def stop_reaction_preview(self) -> None:
        """Stop an isolated preview and leave the original path ready."""

        if self.reaction_preview_track_id is None:
            return
        if self.playback is not None:
            self.playback.stop_current()
        self.reaction_preview_track_id = None
        self.playback_generation += 1
        self.playback_state_busy = False
        self.playback_poll_failures = 0
        self.playback_status = "Ready" if self.runner is not None else "Stopped"
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.pulse_tick = 0
        if isinstance(self.screen, DislikedTracksScreen):
            self.screen.set_preview_status(None, "Preview stopped. The original path is still loaded.")
        self.refresh_session_view()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Create a new local session when the prompt input is submitted."""

        if event.input.id != "prompt-input":
            return
        self.start_request_planning(event.value)

    def on_input_changed(self, event: Input.Changed) -> None:
        """Remember prompt edits made while a background request is planning."""

        if (
            event.input.id == "prompt-input"
            and self.request_busy
            and self.request_pending_prompt is not None
            and event.value.strip() != self.request_pending_prompt
        ):
            self.request_prompt_interacted = True

    @property
    def request_busy(self) -> bool:
        """Return whether a pending plan can still become the current path."""

        return self.request_worker is not None

    def cancel_request_planning(self) -> None:
        """Retire a superseded plan even if its network call is already in flight."""

        if self.request_worker is not None:
            self.request_worker.cancel()
            self.clear_pending_request()

    def clear_pending_request(self) -> None:
        """Release the active worker and the inputs captured for that request."""

        self.request_worker = None
        self.pending_preferences = None
        self.request_pending_prompt = None
        self.request_prompt_interacted = False
        self.request_status_message = ""

    def start_request_planning(
        self,
        prompt: str,
        *,
        history_source_session_id: int | None = None,
        initial: bool = False,
    ) -> None:
        """Finish startup before interaction; plan later Smart requests off-thread."""

        if self.request_busy:
            self.request_status_message = "Request planning already running. Current playback continues."
            self.log_event(self.request_status_message)
            self.refresh_session_view()
            return
        cleaned = prompt.strip()
        prompt_input = self.query_one("#prompt-input", Input)
        if not cleaned:
            self.log_event("Prompt is empty. Type a listening goal first.")
            prompt_input.focus()
            return
        if self.store is None:
            self.report_request_failure("Local store is unavailable.")
            return
        try:
            self.refresh_readiness()
            if readiness_blocks_session(self.readiness):
                if self.runner is None:
                    self.playback_status = "Needs setup"
                if self.readiness == "Files unavailable":
                    self.report_request_failure("Files unavailable. Reconnect and retry.")
                else:
                    self.report_request_failure(f"{self.readiness}. Esc, then c Setup to prepare. {self.readiness_action}")
                prompt_input.focus()
                return
            settings = config.load_config()
            preferences = self.store.preference_snapshot()
            result = None
            if initial or not self.llm_ready(settings):
                result = self.request_planning_job(cleaned, settings, history_source_session_id)
        except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
            self.report_request_failure(f"Request planning failed: {exc}")
            return
        if result is not None:
            self.activate_session(result, preferences=preferences)
            return
        self.pending_preferences = preferences
        self.request_pending_prompt = cleaned
        self.request_prompt_interacted = False
        self.request_status_message = "Planning next path in background; current playback continues."
        prompt_input.value = cleaned
        prompt_input.blur()
        self.log_event(self.request_status_message)
        self.request_worker = self.run_worker(
            partial(
                self.request_planning_job,
                cleaned,
                settings,
                history_source_session_id,
            ),
            name="request-plan",
            group="request",
            description=self.request_status_message,
            exit_on_error=False,
            exclusive=True,
            thread=True,
        )
        self.refresh_session_view()

    def request_planning_job(
        self,
        prompt: str,
        settings: config.TonepathConfig,
        history_source_session_id: int | None,
    ) -> RequestWorkerResult:
        """Parse a request without touching TUI or SQLite state."""

        plan, note = smart_plan_session(prompt, settings)
        return RequestWorkerResult(
            prompt=prompt,
            plan=plan,
            intent_note=note,
            history_source_session_id=history_source_session_id,
        )

    def finish_request_worker(self, worker: Worker[Any], state: WorkerState) -> None:
        """Finish background request planning without replacing state on failure."""

        if worker is not self.request_worker:
            return
        preferences = self.pending_preferences
        interacted = self.request_prompt_interacted
        self.clear_pending_request()
        if state == WorkerState.SUCCESS and isinstance(worker.result, RequestWorkerResult):
            prompt_input = self.query_one("#prompt-input", Input)
            preserve_prompt = interacted or prompt_input.value.strip() != worker.result.prompt
            self.activate_session(worker.result, preferences=preferences, preserve_prompt=preserve_prompt)
            return
        if state == WorkerState.ERROR:
            self.report_request_failure(f"Request planning failed: {worker.error}")
        elif state == WorkerState.CANCELLED:
            self.report_request_failure("Request planning was cancelled.")
        else:
            self.report_request_failure("Request planning returned an unreadable result.")

    def report_request_failure(self, message: str) -> None:
        """Explain a failed request without changing the loaded player."""

        self.request_status_message = f"Kept current path. {message}" if self.runner else message
        self.log_event(self.request_status_message)
        self.refresh_session_view()

    def activate_session(
        self, result: RequestWorkerResult, *, preferences: PreferenceSnapshot | None, preserve_prompt: bool = False
    ) -> None:
        """Persist and activate a completed request plan without autoplay."""

        if self.store is None:
            self.report_request_failure("Local store is unavailable.")
            return
        try:
            new_runner = SessionRunner(
                self.store, result.prompt, plan=result.plan, preferences=preferences,
                require_tags=requires_tags(self.model_runtime_ready, config.load_config()),
            )
        except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
            self.report_request_failure(f"New path failed: {exc}")
            return
        if not new_runner.queue:
            self.refresh_readiness()
            if self.runner is None:
                self.playback_status = "No tracks"
            self.report_request_failure(
                "Files unavailable. Reconnect and retry." if self.readiness == "Files unavailable"
                else "No matches. Esc, then h Disliked or c Setup."
            )
            return
        if self.playback is not None:
            self.playback.stop_current()
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.pulse_tick = 0
        editing_memory = self.right_panel == "memory"
        if not editing_memory:
            self.right_panel = "why"
        self.intent_note = result.intent_note
        self.runner = new_runner
        self.playback = self.playback or PlaybackController(self.store)
        self.playback_status = "Ready"
        prompt_input = self.query_one("#prompt-input", Input)
        if not preserve_prompt:
            prompt_input.value = result.prompt
        if result.intent_note:
            self.log_event(result.intent_note)
        if result.history_source_session_id is None:
            self.request_status_message = f"Ready. Press Space to play. Session: {result.prompt}"
        else:
            self.request_status_message = (
                f"Reran Request from session {result.history_source_session_id} with current "
                "recommendation logic. Press Space to play."
            )
        self.log_event(self.request_status_message)
        self.refresh_session_view()
        if not preserve_prompt and not editing_memory:
            self.query_one("#queue", DataTable).focus()

    def play_available(self, start: int, *, automatic: bool = False) -> None:
        """Follow the loaded order without changing the queue or recording a Skip."""

        if self.runner is None:
            return
        bypassed = self.runner.move_to_available(start, wrap=self.playback_mode == "Repeat Path")
        if bypassed is None:
            # Retry the intended entry, not the track that just finished.
            self.runner.current_index = start if start < len(self.runner.queue) else 0
            self.playback_status = "Stopped"
            self.log_event("No remaining files available. Reconnect and press Space to retry.")
            self.refresh_session_view()
            return
        self.start_current_playback(bypassed=bypassed, automatic=automatic)

    def start_current_playback(
        self, mark_previous_skipped: bool = False, *, bypassed: int = 0, automatic: bool = False
    ) -> None:
        """Start playback for the current candidate if one exists."""

        self.pending_seek_sec = 0.0
        if self.runner is None or self.playback is None:
            return
        try:
            candidate = self.runner.current(refresh_path=True)
        except RuntimeError as exc:
            self.stop_before_track_change(skipped=mark_previous_skipped)
            self.playback_status = "Stopped"
            self.log_event(str(exc))
            self.refresh_session_view()
            return
        if candidate is None:
            self.playback_status = "Finished" if self.runner.queue else "No tracks"
            self.log_event("No current track to play.")
            self.refresh_session_view()
            return
        try:
            paths = [candidate.track.path]
            session_id = self.runner.session_id
            track_id = candidate.track.id if session_id is not None else None
            if automatic:
                self.playback.start(paths, session_id=session_id, track_id=track_id)
            else:
                self.playback.replace(
                    paths, session_id=session_id, track_id=track_id, mark_current_skipped=mark_previous_skipped,
                )
        except RuntimeError as exc:
            self.log_event(str(exc))
            if self.playback_status != "Ready":
                self.playback_status = "Stopped"
                self.live_playback_state = PlaybackState(False, False, None, None, None)
                self.refresh_session_view()
            return
        self.playback_generation += 1
        self.playback_poll_failures = 0
        self.playback_status = "Playing"
        try:
            self.live_playback_state = self.playback.state()
        except RuntimeError as exc:
            self.handle_playback_control_error(exc)
            return
        self.pulse_tick = 0
        if not mark_previous_skipped:
            notice = f"{bypassed} unavailable. " if bypassed else ""
            self.log_event(f"{notice}Playing: {fallback_track_label(candidate.track.title, candidate.track.path.name)}")
        self.ensure_playback_polling()
        self.refresh_session_view()

    def ensure_playback_polling(self) -> None:
        """Start a lightweight TUI-local poller for natural mpv exits."""

        if self.playback_timer is None:
            self.playback_timer = self.set_interval(0.5, self.poll_playback_finished)

    def poll_playback_finished(self) -> None:
        """Update local session state when mpv exits without an explicit stop."""

        if not self.is_running or self.playback is None:
            return
        exit_code = self.playback.poll_exit()
        if exit_code is None:
            if (
                self.playback_status in {"Playing", "Paused"}
                and self.runner is not None
                and not self.playback_state_busy
            ):
                self.playback_state_busy = True
                generation = self.playback_generation
                self.run_worker(
                    partial(self.read_playback_state_job, generation),
                    name="playback-state",
                    group="playback-state",
                    description="Reading mpv playback state",
                    exit_on_error=False,
                    exclusive=True,
                    thread=True,
                )
            return
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.pulse_tick = 0
        if self.reaction_preview_track_id is not None:
            self.reaction_preview_track_id = None
            self.playback_status = "Ready" if self.runner is not None else "Stopped"
            if isinstance(self.screen, DislikedTracksScreen):
                result = "Preview stopped" if exit_code else "Preview finished"
                self.screen.set_preview_status(None, f"{result}. The original path is still loaded.")
            self.refresh_session_view()
            return
        if exit_code:
            self.playback_status = "Stopped"
            if exit_code == EXTERNAL_STOP:
                self.log_event(EXTERNAL_STOP_MESSAGE)
            else:
                self.log_event(f"Playback stopped (mpv exit {exit_code}). Space to retry.")
            self.refresh_session_view()
            return
        if self.runner is not None and self.playback_mode == "Repeat One":
            self.log_event("Repeating current track.")
            self.start_current_playback(automatic=True)
            return
        if self.runner is not None and self.playback_mode in {"Continue Path", "Repeat Path"}:
            following = self.runner.current_index + 1
            if following < len(self.runner.queue) or self.playback_mode == "Repeat Path":
                self.play_available(following, automatic=True)
                return
        if self.playback_mode == "Manual":
            self.playback_status = "Track ended"
            self.log_event("Track ended. Manual mode stops after each track.")
        else:
            self.playback_status = "Finished"
            self.log_event("Playback stopped at the end of the queue.")
        self.refresh_session_view()

    def read_playback_state_job(self, generation: int) -> PlaybackPollResult:
        """Read live mpv state without blocking the Textual event loop."""

        if self.playback is None:
            raise RuntimeError("No playback controller is active.")
        return PlaybackPollResult(generation=generation, state=self.playback.state())

    def finish_playback_state_worker(self, worker: Worker[Any], state: WorkerState) -> None:
        """Apply one background telemetry result without overreacting to a transient timeout."""

        self.playback_state_busy = False
        if not self.is_running or self.playback_status not in {"Playing", "Paused"}:
            return
        if state == WorkerState.SUCCESS and isinstance(worker.result, PlaybackPollResult):
            result = worker.result
            if result.generation != self.playback_generation:
                return
            self.playback_poll_failures = 0
            self.live_playback_state = result.state
            self.playback_status = "Paused" if result.state.paused else "Playing"
            if self.pending_seek_sec and result.state.position_sec is not None:
                seconds, self.pending_seek_sec = self.pending_seek_sec, 0.0
                self.seek_playback(seconds)
            if self.playback_status == "Playing":
                self.pulse_tick += 1
            self.refresh_playback_surfaces()
            return
        if state == WorkerState.ERROR:
            self.playback_poll_failures += 1
            if self.playback_poll_failures >= 3:
                error = worker.error
                detail = error if isinstance(error, RuntimeError) else RuntimeError(str(error))
                self.handle_playback_control_error(detail)

    def refresh_playback_surfaces(self) -> None:
        """Refresh only widgets driven by live playback telemetry."""

        if self.runner is not None and self.reaction_preview_track_id is None:
            self.query_one("#timeline", Static).update(self.timeline_renderable())
        self.query_one("#now-playing", Static).update(self.now_playing_renderable())
        self.query_one("#command-bar", Static).update(self.command_bar_renderable())

    def refresh_session_view(self) -> None:
        """Refresh timeline, queue, why panel, and playback status."""

        if self.runner is None:
            self.render_intake()
            return

        self.apply_panel_titles()
        self.query_one("#status-bar", Static).update(self.status_renderable())
        self.query_one("#timeline", Static).update(self.timeline_renderable())
        self.query_one("#now-playing", Static).update(self.now_playing_renderable())
        self.refresh_right_panel()
        self.query_one("#command-bar", Static).update(self.command_bar_renderable())
        self.refresh_queue()

    def refresh_queue(self) -> None:
        """Show what follows Now, numbered against the entire loaded path."""

        table = self.query_one("#queue", PlayerQueue)
        table.column_budget = table.size.width
        table.clear(columns=True)
        palette = self.palette
        finished = self.playback_status == "Finished"
        start = self.runner.current_index + 1 if self.runner and not finished else 0
        count = max(0, len(self.runner.queue) - start) if self.runner else 0
        caption = "1 track" if count == 1 else f"{count} tracks"
        if not count:
            caption = "End of path" if self.runner and self.runner.queue else ""
        self.query_one("#queue-heading", Static).update(Text.assemble(
            ("REPLAY ORDER" if finished else "UP NEXT", f"bold {palette.primary}"), (f"  {caption}", palette.muted)
        ))
        if not self.runner or not count:
            return

        # Reserve a scrollbar and drop the artist before squeezing the title.
        width = table.size.width - 2
        columns = {"#": 6, "Track": 0}
        if width >= 84:
            columns["Artist"] = min(32, width // 4)
        columns.update(Phase=13, Marks=3, Time=6)
        columns["Track"] = max(6, width - sum(columns.values()))
        for label, size in columns.items():
            table.add_column(label, width=size)

        # Count transitions from the start, including phases already passed.
        phase_index = -1
        previous = None
        for number, candidate in enumerate(self.runner.queue, start=1):
            label = candidate.phase.label
            if label != previous:
                phase_index += 1
                previous = label
            if number <= start:
                continue
            color = phase_color(phase_index, palette)
            track = candidate.track
            title = fallback_track_label(track.title, track.path.name)
            cells = [
                Text.assemble((f"{number:02}  ", palette.muted), ("│", color)),
                Text(truncate(title, columns["Track"] - 2), style=palette.text),
            ]
            if "Artist" in columns:
                cells.append(Text(truncate(display_artist(track), columns["Artist"] - 2), style=palette.muted))
            marks = Text()
            reaction = self.track_reaction(track)
            if reaction == "liked":
                marks.append("♥", style=palette.accent)
            elif reaction == "disliked":
                marks.append("×", style=palette.warning)
            mark, _ = fit_note(candidate)
            if mark:
                marks.append(mark, style=f"bold {palette.warning}" if mark == "!" else palette.secondary)
            duration = format_clock(track.duration) if track.duration else "--:--"
            table.add_row(
                *cells, Text(label.capitalize(), style=color), marks,
                Text(duration, style=palette.muted, justify="right"),
            )

    def timeline_text(self) -> str:
        """Return a compact path timeline for the current plan."""

        return self.timeline_renderable().plain

    def timeline_renderable(self) -> Text:
        """Return the path through the queue, independent of wall time."""

        if self.runner is None:
            return Text("Tonepath", style=f"bold {self.palette.primary}")
        queue = self.runner.queue
        index = self.runner.current_index
        position = self.live_playback_state.position_sec
        if self.playback_status == "Track ended" and index < len(queue):
            position = queue[index].track.duration
        return render_path(
            self.runner.active_plan(), queue, index, position, self.size.width - 6, self.palette,
            finished=self.playback_status == "Finished",
        )

    def now_playing_text(self) -> str:
        """Return the same text as the styled player."""

        return self.now_playing_renderable().plain

    def track_reaction(self, track: Track) -> TrackReaction | None:
        """Return one visible track reaction when local state is available."""

        if self.store is None or track.id is None or not self.store.matching_track(track):
            return None
        return self.store.get_track_reaction(track.id)

    def reaction_badge(self, track: Track) -> Text:
        """Show the same saved reaction during playback and at the end."""

        reaction = self.track_reaction(track)
        if reaction == "liked":
            return Text("♥ Liked", style=f"bold {self.palette.accent}")
        if reaction == "disliked":
            return Text("× Disliked", style=f"bold {self.palette.warning}")
        return Text()

    def now_playing_renderable(self) -> Text:
        """Keep the track identity, reaction and transport visible at any player width."""

        if self.runner is None:
            return Text("No active session.")
        candidate = self.runner.current()
        palette = self.palette
        width = self.size.width - 6
        if self.playback_status == "Finished" and self.runner.queue:
            # A final Skip exhausts the queue without finishing the last track.
            last = self.runner.queue[-1].track
            heading, color = ("✓ Path complete", palette.success) if candidate else ("End of path", palette.text)
            label = "Last track" if candidate else "Skipped"
            title = Text(label.ljust(13), style=palette.muted)
            title.append(truncate(fallback_track_label(last.title, last.path.name), width), style=f"bold {palette.text}")
            return Text.assemble(
                (heading, f"bold {color}"), "\n\n",
                spaced(title, self.reaction_badge(last), width),
                ("\n" + " " * 13 + truncate(display_artist(last), width - 13), palette.muted),
                no_wrap=True, overflow="ellipsis",
            )
        if candidate is None:
            if self.runner.queue:
                return Text("End of path. Press < to go back or / for a new Request.")
            return Text(empty_path_guidance(self.store) if self.store is not None else "Queue is empty.")

        track = candidate.track
        status = f"{playback_symbol(self.playback_status)} {self.playback_status}"
        indent = max(13, cell_len(status) + 2)
        title = Text(status.ljust(indent), style=f"bold {palette.primary}")
        title.append(truncate(fallback_track_label(track.title, track.path.name), width), style=f"bold {palette.text}")
        badge = self.reaction_badge(track)
        if badge:
            badge.append("   ")
        badge.append(f"{self.runner.current_index + 1:02} / {len(self.runner.queue):02}", style=palette.muted)

        artist = Text(" " * indent + truncate(display_artist(track), width), style=palette.muted)
        features = self.store.recording_features(track) if self.store else None
        pulse = Text()
        pulse_width = min(26, width - artist.cell_len - 3, width // 5)
        if features is not None and self.playback_status == "Playing" and pulse_width >= 8:
            energy = features.energy if features.energy is not None else features.arousal_estimate
            if energy is not None:
                pulse = gradient(pulse_meter(energy, self.pulse_tick, pulse_width), palette.primary, palette.secondary)
        return Text.assemble(
            spaced(title, badge, width), "\n", spaced(artist, pulse, width),
            "\n\n", self.progress_renderable(), no_wrap=True, overflow="ellipsis",
        )

    def progress_text(self) -> str:
        """Return the current track progress with no style information."""

        return self.progress_renderable().plain

    def progress_renderable(self) -> Text:
        """Keep an unknown clock distinct from the beginning of a track."""

        if self.playback_status == "Track ended":
            return Text("Space  Replay track", style=self.palette.secondary)
        duration = self.live_playback_state.duration_sec
        elapsed = self.live_playback_state.position_sec
        fraction = None
        start = end = "--:--"
        if duration is not None and duration > 0 and elapsed is not None:
            elapsed = min(max(elapsed, 0.0), duration)
            start, end = format_clock(elapsed), format_clock(duration)
            fraction = elapsed / duration
        palette = self.palette
        right = f"  {end}  ·  vol {self.volume_text()}"
        width = max(4, self.size.width - 6 - len(start) - 2 - len(right))
        return Text.assemble(
            (start + "  ", f"bold {palette.primary}"),
            rail(width, fraction, "●", palette.primary, palette.secondary, palette.muted),
            (right, palette.text),
        )

    def volume_text(self) -> str:
        """Return the volume reported by the managed mpv process."""

        volume = self.live_playback_state.volume
        return "--" if volume is None else f"{volume:.0f}%"

    def explained_track(self) -> CandidateScore | None:
        """Keep the last pick inspectable even after Skip moved past the queue."""

        if self.runner is None:
            return None
        candidate = self.runner.current()
        if candidate is None and self.playback_status == "Finished" and self.runner.queue:
            return self.runner.queue[-1]
        return candidate

    def why_panel_text(self) -> str:
        """Return a compact explanation preview for the right panel."""

        if self.right_panel == "help":
            return self.help_panel_text()
        if self.right_panel == "ai_assist":
            return self.ai_assist_panel_text()
        if self.right_panel == "details" and self.store is not None:
            candidate = self.explained_track()
            if candidate is not None:
                return explain_candidate(self.store, candidate)
        return self.track_summary().plain

    def track_summary(self) -> Text:
        """Lead with the trade-off; leave the full scoring evidence to w."""

        palette = self.palette
        candidate = self.explained_track()
        if candidate is None:
            return Text("Choose a path to see why a track was picked.", style=palette.muted)
        fit = phase_summary(candidate)
        summary = Text()
        summary.append(fit, style=palette.warning if fit.startswith("!") else palette.text)
        notes = preference_notes(candidate)
        if notes:
            summary.append(f"\n\n{PREFERENCES_HEADING}", style=f"bold {palette.accent}")
            for note in notes[:2]:
                summary.append("\n" + truncate(note, 68), style=palette.text)
            if len(notes) > 2:
                summary.append(f"\n+{len(notes) - 2} more · w Details", style=palette.muted)

        summary.append("\n\nEVIDENCE", style=f"bold {palette.secondary}")
        features = self.store.recording_features(candidate.track) if self.store else None
        if features is None:
            summary.append("\nNo audio measurements available.", style=palette.muted)
            return summary
        for label, value, color in (
            ("Vocals", features.vocalness, palette.secondary),
            ("Energy", features.energy, palette.primary),
        ):
            summary.append(f"\n{label}   ", style=palette.text)
            if value is None:
                summary.append("unknown", style=palette.muted)
            else:
                summary.append(evidence_meter(value), style=color)
                summary.append(f"  {value:.2f}", style=f"bold {color}")
        tempo = f"{features.bpm:.0f} BPM" if features.bpm is not None else "Tempo unknown"
        level = f"{features.loudness:.1f} dBFS" if features.loudness is not None else "Level unknown"
        summary.append(f"\n{tempo}  ·  {level}", style=palette.muted)
        summary.append(f"\nConfidence: {candidate.confidence}", style=palette.muted)
        return summary

    def help_panel_text(self) -> str:
        """Return the full TUI keyboard help text."""

        return "\n".join(
            [
                "Help",
                "Playback",
                "Space / p  play / pause / resume; replay the path when complete",
                "Left/Right seek back / forward 10 seconds",
                "Up/Down    volume up / down 5%",
                ">          next track, no feedback",
                "<          previous track, no feedback",
                "x          stop playback",
                "m          Continue Path (default) / Manual / Repeat One / Repeat Path",
                "Feedback",
                "s          not right now; adjusts this path, not future Requests",
                "l          like / clear like; affects future Requests",
                "u          dislike / clear dislike; hides from future Requests",
                "h          browse, preview, and restore disliked tracks",
                "v          avoid vocals for the rest of this path",
                "+          too loud; lower energy for this path",
                "-          too slow; raise energy for this path",
                "Tools",
                "c          Setup / Getting Started",
                "Ctrl+L     listening history",
                "d          Data & Privacy (outside Request or Memory input)",
                "i          AI Assist status",
                "e          expand/collapse events",
                "w          show full selection evidence",
                "Up Next    ! request conflict, ? uncertain vocals, → moved, ♥ liked, × disliked",
                "PgUp/PgDn  scroll open details, help or events",
                "a / r      Codex audit / rerank preview",
                "/ / n      prompt / new request",
                "Esc        finish prompt editing without submitting, or return to the queue",
                "Memory",
                "Ctrl+O     memory notes panel (Control + letter o, not zero)",
                "Ctrl+S     save locally without AI; drafts last until you quit",
                "Ctrl+Enter save and summarize with AI, or summarize saved notes",
                "Ctrl+P     read your profile and manage active preferences",
                "Ctrl+G     review suggestions locally; g generates with AI",
                "j / k      select a suggestion group",
                "Enter      apply the group to future Requests only",
                "Tab        focus Apply / Dismiss / Remove; Shift+Tab from rules to read profile",
                "Dismiss    hide this batch's suggestion; preferences stay active",
                "Remove     stop using one preference; the note stays saved",
                "Theme",
                "t          cycle Warmline / Midnight / High Contrast / Solarized / Catppuccin / Dracula / Jukebox",
                "q          quit when prompt is not focused",
                "Ctrl+Q     quit anytime",
            ]
        )

    def ai_assist_panel_text(self) -> str:
        """Return a redacted AI Assist status explanation."""

        settings = config.load_config()
        try:
            provider = provider_config()
            provider_text = provider.provider
            provider_ready = provider.configured
            key_text = "configured" if provider_ready else f"missing {provider.api_key_env}"
        except ValueError:
            provider_ready = False
            provider_text = "invalid provider"
            key_text = "provider config invalid"
        will_call = "yes, on new prompts" if settings.experience.mode == "smart" and settings.privacy.send_to_llm and provider_ready else "no"
        return "\n".join(
            [
                "AI Assist",
                f"Status: {self.llm_status_label(settings)}",
                f"Provider: {provider_text}",
                f"Key: {key_text}",
                f"Will call LLM: {will_call}",
                "What it does: parse your listening intent. Memory only uses AI when you request a summary or suggestions.",
                "What it will not do: invent BPM, vocalness, tags, or track facts.",
                "Enable:",
                "uv run tonepath setup --preset smart --send-to-llm",
                "Check:",
                "uv run tonepath llm doctor",
            ]
        )

    def why_panel_renderable(self) -> Text:
        """Return styled explanation preview content."""

        if self.right_panel == "why":
            return self.track_summary()

        text = Text()
        for line in self.why_panel_text().splitlines():
            if self.right_panel != "details" and line in {"Help", "AI Assist"}:
                continue
            if text:
                text.append("\n")
            style = self.palette.text
            if line == PREFERENCES_HEADING:
                style = f"bold {self.palette.accent}"
            elif line in {"EVIDENCE", "SCORING NOTES"}:
                style = f"bold {self.palette.secondary}"
            elif line in {"Playback", "Feedback", "Tools", "Memory", "Theme"}:
                style = f"bold {self.palette.primary}"
            elif line.startswith("! "):
                style = self.palette.warning
            text.append(line, style=style)
        return text

    def render_intake(self) -> None:
        """Render the no-session intake state."""

        self.refresh_readiness()
        if readiness_blocks_session(self.readiness):
            guidance = f"Library is not ready: {self.readiness}. {self.readiness_action}"
        elif self.playback_status == "No tracks" and self.request_status_message:
            guidance = self.request_status_message
        elif self.readiness == "Partially ready":
            guidance = self.readiness_action
        elif not self.model_runtime_ready:
            guidance = "Ready for playback. Better vocalness is available after `uv run tonepath models setup essentia-tf`."
        else:
            guidance = "Ready for playback. How are you feeling? What should music help you become?"
        self.apply_panel_titles()
        self.query_one("#status-bar", Static).update(self.status_renderable())
        self.query_one("#timeline", Static).update("PATH  ·  Waiting for a Request")
        self.query_one("#command-bar", Static).update(self.command_bar_renderable())
        self.query_one("#now-playing", Static).update(
            Text.assemble(
                ("○ No session yet\n", f"bold {self.palette.primary}"),
                (guidance, self.palette.text),
            )
        )
        self.refresh_right_panel()
        self.refresh_queue()

    def library_count(self) -> int:
        """Return the number of scanned tracks available to the TUI."""

        return self.library_status.tracks if self.library_status is not None else 0

    def refresh_readiness(self) -> None:
        """Refresh cached library readiness state for TUI decisions."""

        if self.store is None:
            self.library_status = None
            self.readiness = "Needs setup"
            self.readiness_action = "Run `uv run tonepath setup --preset private`."
            return
        settings = config.load_config()
        self.library_status = library_status(self.store)
        self.readiness = readiness_label(self.library_status, self.model_runtime_ready, settings)
        self.readiness_action = status_next_action(self.library_status, self.model_runtime_ready, settings)

    def llm_status_label(self, settings: config.TonepathConfig) -> str:
        """Return a redacted LLM status for the mode/privacy badge."""

        if not settings.privacy.send_to_llm:
            return "AI Assist Off"
        try:
            provider = provider_config()
        except ValueError:
            return "AI Assist Provider Invalid"
        return f"AI Assist Ready: {provider.provider}" if provider.configured else f"AI Assist Missing Key: {provider.provider}"

    def status_renderable(self) -> Text:
        """Keep player mode and privacy visible while background work is in progress."""

        palette = self.palette
        brand = gradient("▂▅█▃", palette.primary, palette.secondary)
        brand.append("  TONEPATH", style=f"bold {palette.text}")
        if self.setup_prepare_busy:
            brand.append("   Preparing library", style=palette.primary)
        elif self.request_busy:
            brand.append("   Planning next path", style=palette.primary)
        elif self.runner is None:
            brand.append("   " + ("Enter to plan" if self.library_count() else "Setup required"), style=palette.primary)
        settings = config.load_config()
        state = Text(settings.experience.mode.title(), style=f"bold {palette.secondary}")
        separator = " · " if self.size.width < 104 else "  ·  "
        state.append(separator + self.playback_mode, style=palette.text)
        ai = self.status_ai_label(settings)
        if self.size.width >= 104:
            if self.library_status and self.readiness == "Partially ready":
                ready = self.library_status.ready_count(self.model_runtime_ready, settings)
                state.append(f"{separator}{ready}/{self.library_count()} ready", style=palette.muted)
            else:
                state.append(f"{separator}{self.library_count()} tracks", style=palette.muted)
        if brand.cell_len + state.cell_len + len(ai) + len(separator) + 1 > self.size.width - 6:
            ai = ai.partition(":")[0]
        state.append(separator + ai, style=palette.muted)
        return spaced(brand, state, self.size.width - 6)

    def command_bar_renderable(self) -> Text:
        """Return the persistent player command bar."""

        if self.playback_status == "Finished":
            edit = "Edit" if self.size.width < 104 else "Edit Request"
            commands = [("Space", "Replay path"), ("/", edit), ("n", "New Request")]
            if self.runner and self.runner.current_index < len(self.runner.queue):
                commands.extend([("l", "Like"), ("u", "Dislike"), ("w", "Why")])
        else:
            transport = {"Playing": "Pause", "Paused": "Resume", "Track ended": "Replay track"}
            commands = [
                ("Space", transport.get(self.playback_status, "Play")),
                (">", "Next"), ("s", "Skip"), ("l", "Like"), ("u", "Dislike"),
                ("w", "Why"), ("<", "Prev"), ("/", "Request"),
            ]
        commands.extend([
            ("m", "Mode"),
            ("Ctrl+L", "History"),
            ("d", "Data"),
            ("Ctrl+O", "Memory"),
            ("t", "Theme"),
        ])
        if not config.config_path().exists() or readiness_blocks_session(self.readiness):
            commands.insert(0, ("c", "Setup"))
        if self.store is not None and self.store.list_track_reactions("disliked"):
            commands.insert(5, ("h", "Disliked"))
        editing_note = isinstance(self.focused, MemoryEditor)
        if editing_note:
            commands = [("Ctrl+S", "Save locally"), ("Ctrl+Enter", "Save + AI summary"), ("Ctrl+O", "Hide Memory")]
        elif isinstance(self.focused, Button) and self.right_panel in {"memory_profile", "memory_suggestions"}:
            commands = [("Enter", self.focused.label.plain), ("Tab", "Next action"), ("Esc", "Back")]
        elif self.right_panel == "memory_profile":
            commands[:0] = [("Ctrl+O", "Memory"), ("Ctrl+G", "Suggestions"), ("PgUp/PgDn", "Scroll")]
            if getattr(self.focused, "id", None) == "profile-rules":
                commands[:0] = [("Tab", "Remove…"), ("Shift+Tab", "Profile")]
        elif self.right_panel == "memory_suggestions":
            commands[:0] = [("Ctrl+P", "Profile"), ("Ctrl+O", "Memory")]
            if getattr(self.focused, "id", None) == "memory-suggestions" and self.memory_suggestions:
                commands[:0] = [("Enter", self.query_one("#apply-suggestion", Button).label.plain),
                                ("j/k", "Move"), ("Tab", "Actions")]
        if getattr(self.focused, "id", None) == "prompt-input":
            commands.insert(0, ("Enter", "Submit"))
            commands.insert(1, ("Esc", "Done"))
            commands.insert(2, ("Ctrl+Q", "Quit"))
        # Emphasize the current action, then keep a stable Help anchor on the right.
        palette = self.palette
        text = Text(no_wrap=True, overflow="ellipsis")
        help_key = Text.assemble(("?  ", f"bold {palette.secondary}"), ("Help ", palette.text))
        if editing_note:
            help_key = Text()
        for key, label in dict(commands).items():
            width = len(key) + len(label) + 3 + bool(text)
            if text.cell_len + width + 1 + help_key.cell_len > self.size.width:
                continue
            if text:
                text.append(" ")
                style = f"bold {palette.secondary}"
            else:
                style = f"bold {palette.background} on {palette.primary}"
            text.append(f" {key} ", style=style)
            text.append(f" {label}", style=palette.text)
        return spaced(text, help_key, self.size.width)

    def status_ai_label(self, settings: config.TonepathConfig) -> str:
        """Return a compact AI Assist label for the status bar."""

        if not settings.privacy.send_to_llm:
            return "AI off"
        try:
            provider = provider_config()
        except ValueError:
            return "AI invalid"
        return f"AI {provider.provider}" if provider.configured else f"AI key missing: {provider.provider}"

    def install_themes(self) -> None:
        """Register Tonepath palettes with Textual's theme system."""

        for palette in PALETTES:
            self.register_theme(
                Theme(
                    name=palette.key,
                    primary=palette.primary,
                    secondary=palette.secondary,
                    warning=palette.warning,
                    success=palette.success,
                    accent=palette.accent,
                    foreground=palette.text,
                    background=palette.background,
                    surface=palette.surface,
                    panel=palette.panel,
                    dark=palette.dark,
                )
            )

    def latest_codex_preview(self) -> list[str] | None:
        """Return a compact rerank preview from the newest Codex audit for this session."""

        if self.runner is None:
            return None
        current_prompt = self.runner.active_plan().request.prompt
        try:
            payload = evaluate_rerank(current_prompt)
        except RuntimeError:
            return None
        if not payload.get("found"):
            return None
        counts = payload.get("counts")
        details = payload.get("details")
        if not isinstance(counts, dict) or not isinstance(details, list):
            return ["Latest Codex audit result is unreadable."]
        lines = [
            (
                f"Rerank preview: keep {counts.get('keep', 0)} · demote {counts.get('demote', 0)} · "
                f"reject {counts.get('reject', 0)} · not audited {counts.get('not_audited', 0)}"
            )
        ]
        for row in details[:3]:
            if not isinstance(row, dict):
                continue
            track = row.get("track")
            if not isinstance(track, dict):
                continue
            title = track.get("title") or "unknown"
            artist = track.get("artist") or "unknown"
            lines.append(f"{row.get('decision', 'not_audited')}: {title} - {artist} · {row.get('suggested_action')}")
        return lines

    def show_empty_library(self) -> None:
        """Render setup guidance when no local tracks are available."""

        self.query_one("#timeline", Static).update("Tonepath: setup required")
        self.playback_status = "No tracks"
        self.query_one("#status-bar", Static).update(self.status_renderable())
        self.query_one("#prompt-input", Input).value = ""
        self.query_one("#now-playing", Static).update(
            "No tracks in the current library.\n\nPress c to check music folders in Setup, then choose Prepare Library."
        )
        self.refresh_right_panel()
        self.query_one("#command-bar", Static).update(self.command_bar_renderable())
        self.log_event("No scanned tracks in the current library.")

    def log_event(self, message: str) -> None:
        """Append an event to the bottom log panel."""

        summary = Text(no_wrap=True, overflow="ellipsis")
        summary.append(" e Events  ", style=self.palette.secondary)
        summary.append(" ".join(message.splitlines()), style=self.palette.muted)
        self.query_one("#event-summary", Static).update(summary)
        self.query_one("#event-log RichLog", RichLog).write(message)

    def apply_panel_titles(self) -> None:
        """Apply stable panel titles to the TUI widgets."""

        self.query_one("#why-heading", Static).update(Text.assemble(
            ("WHY THIS TRACK", f"bold {self.palette.secondary}"), ("   w Details", self.palette.muted)
        ))
        titles = {"details": "Why · Esc Back", "help": "Help · Esc Back", "ai_assist": "AI Assist · Esc Back"}
        self.query_one("#why-panel").border_title = titles.get(self.right_panel, "Why")
        memory_input = self.query_one("#memory-input", TextArea)
        memory_input.border_title = "Memory"
        profile = self.query_one("#profile-scroll", VerticalScroll)
        profile.border_title = "Memory Profile"
        profile.border_subtitle = "Context only"
        self.query_one("#memory-suggestions", DataTable).border_title = "Suggestions · g Generate with AI"
        self.query_one("#event-log").border_title = "Events · e Close"
        self.query_one("#prompt-input", Input).border_title = "Request"

    def show_right_panel(self) -> None:
        """Show only the widget backing the active right-panel mode."""

        memory_input = self.query_one("#memory-input", TextArea)
        if self.right_panel != "memory" and bool(getattr(memory_input, "display", False)):
            self.memory_draft = memory_input.text
        self.query_one("#body").set_class(self.right_panel != "why", "reading")
        self.query_one("#right-pane").set_class(self.right_panel == "why", "preview")
        self.query_one("#why-heading").display = self.right_panel == "why"
        self.query_one("#why-panel").display = self.right_panel in {"why", "details", "help", "ai_assist"}
        memory_input.display = self.right_panel == "memory"
        self.query_one("#profile-scroll", VerticalScroll).display = self.right_panel == "memory_profile"
        self.query_one("#memory-links", Static).display = self.right_panel == "memory"
        self.refresh_memory_notice()
        self.query_one("#memory-suggestions", DataTable).display = self.right_panel == "memory_suggestions"
        profile = self.right_panel == "memory_profile"
        suggestions = self.right_panel == "memory_suggestions"
        self.query_one("#profile-rules", DataTable).display = profile
        detail = self.query_one("#review-scroll", VerticalScroll)
        detail.set_class(suggestions, "review")
        detail.display = profile or (suggestions and bool(self.memory_suggestions))
        self.query_one("#preference-actions").display = profile or (suggestions and bool(self.memory_suggestions))
        self.query_one("#apply-suggestion", Button).display = suggestions
        self.query_one("#dismiss-suggestion", Button).display = suggestions
        self.query_one("#remove-preference", Button).display = profile

    def refresh_right_panel(self) -> None:
        """Refresh the active right-panel widget."""

        self.apply_panel_titles()
        self.show_right_panel()
        if self.right_panel in {"why", "details", "help", "ai_assist"}:
            self.query_one("#why-text", Static).update(self.why_panel_renderable())
        elif self.right_panel == "memory":
            memory_input = self.query_one("#memory-input", TextArea)
            self.query_one("#memory-links", Static).update(Text.assemble(
                ("Ctrl+P", f"bold {self.palette.secondary}"), " Profile    ",
                ("Ctrl+G", f"bold {self.palette.secondary}"), " Suggestions",
            ))
            self.update_draft_label(memory_input)
        elif self.right_panel == "memory_profile":
            profile = memory_profile_text()
            if profile == DEFAULT_MEMORY_PROFILE:
                profile = "No summary yet. Use Ctrl+O to write a note and Ctrl+Enter to summarize with AI."
            else:
                profile = LAST_CONSOLIDATED_SEQUENCE_RE.sub("", profile).removeprefix("# Tonepath Memory Profile").strip()
            self.query_one("#memory-profile", Static).update(Text(profile))
            self.refresh_profile_rules()
        elif self.right_panel == "memory_suggestions":
            self.refresh_memory_suggestions()

    def refresh_memory_notice(self) -> None:
        """Show progress or the current panel's last result, never as a selectable row."""

        notice = self.query_one("#memory-notice", Static)
        message = self.memory_status_message if self.memory_status_panel == self.right_panel else ""
        if not message and self.memory_busy:
            if self.memory_worker_kind == "consolidate" and self.right_panel in {"memory", "memory_profile"}:
                message = "Updating profile with AI…"
            elif self.memory_worker_kind == "suggestions" and self.right_panel == "memory_suggestions":
                message = "Generating suggestions with AI…"
        self.query_one("#review-scroll").set_class(bool(message), "with-notice")
        notice.display = bool(message)
        notice.update(Text(message, style=self.palette.primary))

    @on(TextArea.Changed, "#memory-input")
    def on_memory_changed(self, event: TextArea.Changed) -> None:
        """Editing a new draft makes any previous save receipt obsolete."""

        self.update_draft_label(event.text_area)
        if event.text_area.text != self.memory_draft and self.memory_status_panel == "memory":
            self.memory_status_panel = ""
            self.refresh_memory_notice()
        self.memory_draft = event.text_area.text

    def update_draft_label(self, editor: TextArea) -> None:
        """Keep draft status separate from AI work on previously saved notes."""

        editor.border_subtitle = "Unsaved draft" if editor.text else "New note"

    def sync_memory_draft(self) -> None:
        """Read the editor directly, including edits queued just before a shortcut."""

        editor = self.query_one("#memory-input", TextArea)
        self.memory_draft = editor.text
        self.update_draft_label(editor)

    def save_memory_draft(self) -> bool:
        """Persist the current memory draft to local memory logs."""

        self.sync_memory_draft()
        body = self.memory_draft.strip()
        if not body:
            self.report_memory("memory", "Write a note before saving.")
            return False
        try:
            add_memory_log(body, source="tui")
        except (OSError, ValueError) as exc:
            self.report_memory("memory", f"Could not save. Draft kept. {exc}")
            return False
        self.memory_draft = ""
        self.query_one("#memory-input", TextArea).load_text("")
        return True

    def llm_ready(self, settings: config.TonepathConfig) -> bool:
        """Return whether the TUI may call its configured LLM."""

        if not settings.privacy.send_to_llm:
            return False
        try:
            provider = provider_config()
        except ValueError:
            return False
        return provider.configured

    def refresh_profile_rules(self) -> None:
        """Show active, removable preferences separately from editable Memory notes."""

        table = self.query_one("#profile-rules", DataTable)
        table.border_title = "Active preferences"
        table.border_subtitle = "Future Requests only"
        table.clear(columns=True)
        table.add_column("Preference", width=self.preference_column_width(table))
        rules = self.store.list_profile_rules() if self.store is not None else []
        self.displayed_rules = {rule.id: rule for rule in rules if rule.id is not None}
        table.display = bool(rules)
        self.query_one("#preference-actions").display = bool(rules)
        ids = list(self.displayed_rules)
        if self.selected_profile_rule_id not in ids:
            self.selected_profile_rule_id = ids[0] if ids else None
        for rule in rules:
            payload = active_rule_payload(rule)
            label = f"{payload['scope'].capitalize()}   {preference_effect(payload, short=True)}"
            table.add_row(Text(label), key=str(rule.id), height=None)
        if rules:
            table.move_cursor(row=ids.index(self.selected_profile_rule_id))
        self.query_one("#remove-preference", Button).disabled = not rules
        self.refresh_preference_detail()

    def refresh_preference_detail(self) -> None:
        """Show the selected review item without hiding its full rationale."""

        if self.right_panel == "memory_profile":
            rule = self.displayed_rules.get(self.selected_profile_rule_id)
            changes = [active_rule_payload(rule)] if rule else []
            source = rule.source if rule else ""
        elif self.right_panel == "memory_suggestions" and self.memory_suggestions:
            group = self.memory_suggestions[self.selected_memory_suggestion_index]
            changes = group["changes"]
            source = group["source"]
            count = len(changes)
            label = f"Apply {count} {'change' if count == 1 else 'changes'}"
            self.query_one("#apply-suggestion", Button).label = label
            self.query_one("#command-bar", Static).update(self.command_bar_renderable())
        else:
            return

        detail = self.query_one("#preference-detail", Static)
        self.query_one("#review-scroll", VerticalScroll).scroll_home(animate=False)
        if not changes:
            detail.update("No active preferences.")
            return
        palette = self.palette
        text = Text()
        text.append(preference_scope(changes[0]["scope"]), style=f"bold {palette.secondary}")
        text.append(f"  ·  {preference_source(source)}", style=palette.muted)
        width = self.preference_pane_width() - 4
        for change in changes:
            effect = preference_effect(change)
            confidence = f"{change['confidence'].capitalize()} confidence"
            separator = "  ·  " if cell_len(effect + confidence) + 5 <= width else "\n  "
            text.append(f"\n{effect}", style=palette.text)
            text.append(separator + confidence, style=palette.muted)
        reasons = dict.fromkeys(change["rationale"] for change in changes if change["rationale"])
        if reasons:
            text.append("\nWhy  ", style=f"bold {palette.primary}")
            text.append(" ".join(reasons), style=palette.text)
        detail.update(text)

    def load_memory_suggestions(self) -> None:
        """Load pending profile suggestions for the TUI memory panel."""

        self.memory_suggestions = preference_review_groups()
        self.selected_memory_suggestion_index = min(
            self.selected_memory_suggestion_index, max(0, len(self.memory_suggestions) - 1)
        )

    def preference_pane_width(self) -> int:
        """In narrow mode the hidden pane takes the full body width when revealed."""

        pane = "#body" if self.default_screen.has_class("narrow") else "#right-pane"
        return self.query_one(pane).content_size.width

    def preference_column_width(self, table: DataTable) -> int:
        """Reserve column padding and scrollbar space before the panel is revealed."""

        return max(16, self.preference_pane_width() - table.styles.gutter.width - 4)

    def refresh_memory_suggestions(self) -> None:
        """Render memory-derived suggestions in the right-panel table."""

        table = self.query_one("#memory-suggestions", DataTable)
        table.clear(columns=True)
        table.add_column("Suggestions", width=self.preference_column_width(table))
        table.border_subtitle = "Future Requests only"
        items = self.memory_suggestions
        self.query_one("#apply-suggestion", Button).disabled = not items
        self.query_one("#dismiss-suggestion", Button).disabled = not items
        self.refresh_preference_detail()
        if not items:
            table.add_row(Text("No pending suggestions.", style=self.palette.muted), height=None)
            self.query_one("#command-bar", Static).update(self.command_bar_renderable())
            return
        for item in items:
            summary = " · ".join(preference_effect(change, short=True) for change in item["changes"])
            label = f"{item['scope'].capitalize()}   {summary}"
            table.add_row(Text(label), key=str(item["group_id"]), height=None)
        table.move_cursor(row=self.selected_memory_suggestion_index, column=0, animate=False)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Keep the selected memory suggestion aligned with the table cursor."""

        if event.data_table.id == "profile-rules" and event.row_key is not None:
            self.selected_profile_rule_id = int(event.row_key.value)
            self.refresh_preference_detail()
            return
        if event.data_table.id != "memory-suggestions" or self.right_panel != "memory_suggestions":
            return
        if event.cursor_row < len(self.memory_suggestions):
            self.selected_memory_suggestion_index = event.cursor_row
            self.refresh_preference_detail()


def run_tui(prompt: str | None = None) -> None:
    """Run the Tonepath terminal interface."""

    TonepathApp(prompt=prompt).run()


def truncate(value: str, limit: int) -> str:
    """Truncate long labels for stable terminal layout."""

    value = " ".join(value.split())
    if cell_len(value) <= limit:
        return value
    return set_cell_size(value, max(limit - 1, 0)).rstrip() + "…"


def playback_symbol(status: str) -> str:
    """Return a stable text-friendly playback symbol."""

    if status == "Playing":
        return "●"
    if status == "Paused":
        return "Ⅱ"
    if status in {"Stopped", "Finished", "Track ended"}:
        return "■"
    if status.startswith("Need") or status == "No tracks":
        return "!"
    return "○"


def pulse_meter(level: float, tick: int, width: int = 8) -> str:
    """Return a subtle animated energy pulse indicator."""

    glyphs = ("▁", "▂", "▃", "▄", "▅", "▆")
    bounded = min(max(level, 0.0), 1.0)
    values = []
    for index in range(width):
        envelope = sin(pi * (index + 1) / (width + 1))
        wave = 0.65 + 0.2 * sin(index * 0.7 + tick) + 0.15 * sin(index * 2.4 - tick)
        values.append(glyphs[round((2 + 3 * bounded) * envelope * wave)])
    return "".join(values)


def evidence_meter(value: float) -> str:
    """Show a normalized estimate; only draw a meter when the value is known."""

    filled = min(max(round(value * 10), 0), 10)
    return "▮" * filled + "▯" * (10 - filled)


def should_auto_open_setup() -> bool:
    """Return whether this looks like a truly new home without saved setup."""

    if config.config_path().exists():
        return False
    home = config.app_home()
    if not home.exists():
        return True
    try:
        return not any(home.iterdir())
    except OSError:
        return False
