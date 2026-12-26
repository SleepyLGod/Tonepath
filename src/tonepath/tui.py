"""Textual terminal interface for Tonepath."""

from __future__ import annotations

import shutil
import sqlite3
from dataclasses import dataclass
from functools import partial
from typing import Any

from rich.cells import cell_len, set_cell_size
from rich.text import Text

from tonepath import config, preparation as tonepath_preparation
from tonepath.db import TonepathStore
from tonepath.display import display_artist, fallback_track_label, path_timing
from tonepath.experience import smart_plan_session
from tonepath.evaluation import evaluate_rerank
from tonepath.llm import provider_config
from tonepath.memory import (
    add_memory_log,
    build_memory_evidence,
    consolidate_memory_with_llm,
    memory_profile_text,
    memory_suggestions_from_llm,
    save_consolidated_memory_profile,
    write_memory_evidence,
)
from tonepath.model_runtime import model_runtime_status
from tonepath.models import PREFERENCE_REASON_PREFIXES, CandidateScore, FeedbackType, PreferenceSnapshot, ProfileRule, SessionPlan, TrackReaction
from tonepath.playback import PlaybackControlError
from tonepath.playback_controller import PlaybackController, PlaybackState
from tonepath.preparation import PreparationEvent, PreparationOptions, PreparationResult
from tonepath.profile import (
    active_rule_payload,
    apply_suggestion_group,
    dismiss_suggestion_group,
    pending_suggestion_groups,
    profile_learning_hint,
    save_suggestions,
    suggestion_change,
)
from tonepath.readiness import LibraryStatus, library_status, readiness_blocks_session, readiness_label, status_next_action
from tonepath.session import SessionRunner
from tonepath.selector import empty_path_guidance
from tonepath.tui_theme import PALETTE_BY_KEY, PALETTES, TonepathPalette, next_theme, normalize_theme

try:
    from textual import events, on
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical, VerticalScroll
    from textual.theme import Theme
    from textual.screen import ModalScreen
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
PLAYBACK_MODES = ("Manual", "Continue Path", "Repeat One", "Repeat Path")


@dataclass(frozen=True)
class MemoryWorkerResult:
    """Result payload returned from a background memory task."""

    kind: str
    status_message: str
    event_message: str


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


class SuggestionTable(DataTable):
    """A mouse click selects a row; only Enter or the Apply button commits it."""

    BINDINGS = [Binding("enter", "app.apply_memory_suggestion", "Apply", show=False)]


class PlayerQueue(DataTable):
    """Measure the queue itself, after the split pane has been laid out."""

    column_budget = 0

    def on_resize(self, event: events.Resize) -> None:
        if self.size.width > 0 and self.size.width != self.column_budget:
            self.app.refresh_queue()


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
            yield Static(Text(f"Remove this preference?\n\n{self.description}\n\nOnly future Requests change. Notes, reactions and this path stay intact."))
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
        padding: 0 2;
        text-style: bold;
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
        height: 3;
        margin: 0 1;
        padding: 0 2;
        text-style: bold;
        background: $panel;
        border: round $primary;
        border-title-color: $primary;
        border-title-align: right;
        color: $primary;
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
    #memory-profile,
    #memory-suggestions {
        padding: 1 2;
        background: $panel;
        border: round $surface;
        color: $foreground;
    }

    #now-playing {
        height: 7;
        margin: 0 1;
        padding: 0 2;
        border-left: heavy $primary;
        border-title-color: $primary;
    }

    #queue {
        width: 3fr;
        height: 1fr;
        background: $panel;
        border: round $surface;
        border-title-color: $primary;
        color: $foreground;
    }

    #queue .datatable--header,
    #profile-rules .datatable--header {
        text-style: bold;
        color: $primary;
        background: $surface;
    }

    #queue .datatable--cursor {
        text-style: bold;
        color: auto;
        background: $primary;
    }

    #profile-rules .datatable--cursor {
        text-style: bold;
        color: $foreground;
        background: $primary;
    }

    #queue .datatable--odd-row {
        background: $panel;
    }

    #queue .datatable--even-row {
        background: $surface;
    }

    #why-panel,
    #memory-input,
    #memory-profile,
    #memory-suggestions {
        height: 1fr;
        border-title-color: $secondary;
    }

    #memory-input:focus {
        border: round $accent;
        border-title-color: $accent;
    }

    #memory-suggestions, #memory-profile {
        padding: 0 1;
        overflow-y: auto;
    }
    #memory-profile { min-height: 3; }
    #profile-rules {
        height: 1fr;
        min-height: 4;
        max-height: 8;
        border: round $surface;
        border-title-color: $secondary;
        background: $panel;
        color: $foreground;
    }
    #preference-detail { height: auto; max-height: 25%; padding: 0 1; overflow-y: auto; }
    #preference-actions { height: 3; }
    #preference-actions Button { min-width: 10; margin-right: 1; }

    #event-log {
        height: 1;
        margin: 0 1;
        background: $surface;
    }

    #event-summary { padding: 0 1; color: $foreground; }
    #event-log RichLog { display: none; height: 1fr; }
    #event-log.expanded {
        height: 30%;
        max-height: 16;
        border: round $panel;
        border-title-color: $foreground;
        color: $foreground;
    }
    #event-log.expanded #event-summary { display: none; }
    #event-log.expanded RichLog { display: block; }

    .narrow #right-pane { display: none; margin-left: 0; }
    .narrow #body.reading #queue { display: none; }
    .narrow #body.reading #right-pane { display: block; }

    .short #timeline { height: 1; border: none; padding: 0 1; }
    .short #event-log.expanded { height: 6; }
    .short #why-panel, .short #memory-input { padding: 0 1; }

    #command-bar {
        height: 1;
        background: $surface;
        color: $foreground;
    }
    """

    BINDINGS = [
        Binding("/", "focus_prompt", "Prompt", show=False, priority=True),
        Binding("n", "new_prompt", "New", show=False, priority=True),
        Binding("space", "play", "Play", key_display="Space"),
        Binding("p", "play", "Play", show=False),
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
        Binding("ctrl+s", "save_memory", "Save memory", show=False, priority=True),
        Binding("ctrl+enter", "save_and_learn_memory", "Save + learn", show=False, priority=True),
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
        self.playback_state_busy = False
        self.playback_poll_failures = 0
        self.reaction_preview_track_id: int | None = None
        self.model_runtime_ready = False
        self.library_status: LibraryStatus | None = None
        self.readiness = "Needs setup"
        self.readiness_action = "Run `uv run tonepath setup --preset private`."
        self.intent_note: str | None = None
        self.playback_mode = "Manual"
        self.events_expanded = False
        self.right_panel = "why"
        self.memory_draft = ""
        self.memory_busy = False
        self.memory_worker_kind: str | None = None
        self.memory_status_message = ""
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
            yield PlayerQueue(id="queue", cursor_type="row")
            with Vertical(id="right-pane"):
                with VerticalScroll(id="why-panel"):
                    yield Static("", id="why-text")
                yield TextArea(
                    "",
                    id="memory-input",
                    soft_wrap=True,
                    show_line_numbers=False,
                    placeholder="Write a private note, rant, monologue, or listening context... / 可以写吐槽、独白、心情和偏好",
                )
                yield Static("", id="memory-profile")
                yield SuggestionTable(id="memory-suggestions")
                yield DataTable(id="profile-rules")
                yield Static("", id="preference-detail")
                with Horizontal(id="preference-actions"):
                    yield Button("Apply", id="apply-suggestion")
                    yield Button("Dismiss", id="dismiss-suggestion")
                    yield Button("Remove...", id="remove-preference")
        with Vertical(id="event-log"):
            yield Static("", id="event-summary")
            yield RichLog(wrap=True, min_width=1, markup=False)
        yield Static("", id="command-bar")

    def on_mount(self) -> None:
        """Load local state and render the first session view."""

        self.store = TonepathStore()
        self.install_themes()
        self.theme = self.theme_key
        self.apply_panel_titles()
        self.update_layout_classes()
        suggestions = self.query_one("#memory-suggestions", DataTable)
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
        elif not self.model_runtime_ready:
            self.log_event("Better vocalness is available after `uv run tonepath models setup essentia-tf`.")
        if self.initial_prompt is None:
            self.render_intake()
            self.log_event("Type a listening goal, then press Enter.")
            self.query_one("#prompt-input", Input).focus()
            return
        self.create_session(self.initial_prompt)

    def update_layout_classes(self) -> None:
        """Stack the queue and tools when a readable second column won't fit."""

        self.layout_size = self.size
        self.default_screen.set_class(self.size.width < 104, "narrow")
        self.default_screen.set_class(self.size.height < 30, "short")

    def on_resize(self, event: events.Resize) -> None:
        """Reflow only the presentation, without restarting playback or editing drafts."""

        if self.store is not None and event.size != self.layout_size:
            self.call_after_refresh(self.reflow_player)

    def reflow_player(self) -> None:
        """Recalculate text budgets after Textual has accepted the terminal size."""

        self.update_layout_classes()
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
        if action in {"focus_prompt", "new_prompt"} and isinstance(self.focused, (Input, TextArea)):
            return False
        if action in {"save_memory", "save_and_learn_memory"}:
            return self.right_panel == "memory" and getattr(self.focused, "id", None) == "memory-input"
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
        was_playing = self.playback_status == "Playing"
        if not self.apply_feedback("skip"):
            return
        candidate = self.runner.current()
        if was_playing and candidate is not None:
            self.start_current_playback(mark_previous_skipped=True)
            return
        self.stop_before_track_change(skipped=True)
        if candidate is None:
            self.playback_status = "Finished"
            self.log_event("Skipped. No next track available.")
        else:
            self.log_event(f"Skipped to: {candidate.track.title or candidate.track.path.name}")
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
        moved = self.runner.move_next() if direction > 0 else self.runner.move_previous()
        if not moved:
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
        self.log_event(f"Moved to {'next' if direction > 0 else 'previous'} track without feedback: {label}")
        if was_playing:
            self.start_current_playback()
            return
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
        try:
            self.playback.seek_relative(seconds)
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
        if isinstance(focused, DataTable) and focused.id in {"memory-suggestions", "profile-rules"}:
            if direction in {"up", "down"}:
                getattr(focused, f"action_cursor_{direction}")()
            return True
        return False

    def handle_playback_control_error(self, exc: RuntimeError) -> None:
        """Stop playback that can no longer be controlled and report why."""

        if self.playback is not None:
            self.playback.stop_current()
        self.playback_generation += 1
        self.playback_state_busy = False
        self.playback_poll_failures = 0
        self.playback_status = "Stopped"
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.log_event(f"Playback control failed; stopped mpv: {exc}")
        self.refresh_session_view()

    def action_stop_playback(self) -> None:
        """Stop active playback without exiting the TUI."""

        if self.playback is None:
            self.log_event("No playback controller.")
            return
        try:
            stopped = self.playback.stop_current(include_recorded=True)
        except PlaybackControlError as exc:
            self.log_event(str(exc))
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
            self.query_one("#status-bar", Static).update(self.status_bar_text(extra="Preparing library"))

    def on_privacy_data_deleted(self, event: PrivacyDataDeleted) -> None:
        """Reconcile in-memory player state with components actually deleted."""

        result = event.result
        changed = set(result.changed_categories)
        memory_cleared = category_delete_completed(result, "memory")
        personalization_cleared = category_delete_completed(result, "personalization")
        if memory_cleared:
            self.memory_draft = ""
            self.memory_status_message = "Memory was deleted from Tonepath active storage."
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
            self.log_event(f"History omitted missing file: {label}")
        self.log_event(
            f"Loaded exact history path from session {result.source_session_id}. Press Space to play."
        )
        self.refresh_session_view()

    def action_save_memory(self) -> None:
        """Save the current memory draft to the local memory log only."""

        if not self.save_memory_draft():
            return
        self.memory_status_message = "Memory saved locally. Use Ctrl+Enter when you want to update the profile."
        self.right_panel = "memory"
        self.refresh_session_view()

    def action_save_and_learn_memory(self) -> None:
        """Save the current memory draft and consolidate new logs with explicit AI Assist."""

        if self.memory_busy:
            self.show_memory_task_busy("memory")
            return
        self.sync_memory_draft()
        had_draft = bool(self.memory_draft.strip())
        saved = self.save_memory_draft(allow_empty=True)
        if had_draft and not saved:
            return
        settings = config.load_config()
        if not self.llm_ready(settings):
            if saved:
                self.memory_status_message = "Memory saved locally. AI Assist is not ready, so profile was not updated."
            else:
                self.memory_status_message = "AI Assist is not ready. Run setup smart with send-to-llm, then try again."
            self.right_panel = "memory"
            self.log_event(self.memory_status_message)
            self.refresh_session_view()
            return
        if self.store is None:
            self.memory_status_message = "Local store is unavailable."
            self.right_panel = "memory"
            self.refresh_session_view()
            return
        self.start_memory_worker("consolidate", "memory", self.consolidate_memory_job)

    def action_memory_profile(self) -> None:
        """Show the consolidated memory profile without clearing the memory draft."""

        if self.tool_screen_is_open():
            return
        self.sync_memory_draft()
        self.right_panel = "memory_profile"
        self.refresh_session_view()
        if self.displayed_rules:
            self.query_one("#profile-rules", DataTable).focus()

    def action_memory_suggestions(self) -> None:
        """Open local suggestions without sending any text."""

        if self.tool_screen_is_open():
            return
        self.sync_memory_draft()
        if not self.memory_busy:
            self.memory_status_message = "No pending suggestions. Press g to generate with AI."
        self.load_memory_suggestions()
        self.right_panel = "memory_suggestions"
        self.refresh_session_view()
        self.query_one("#memory-suggestions", DataTable).focus()

    def action_generate_suggestions(self) -> None:
        """Generate memory-derived profile suggestions without applying them."""

        if self.tool_screen_is_open() or self.right_panel != "memory_suggestions":
            return
        if self.focused is not self.query_one("#memory-suggestions", DataTable):
            return
        if self.memory_busy:
            self.show_memory_task_busy("memory_suggestions")
            return
        self.sync_memory_draft()
        settings = config.load_config()
        if not self.llm_ready(settings):
            self.memory_status_message = "AI Assist is not ready. Run `uv run tonepath setup --preset smart --send-to-llm`."
            self.right_panel = "memory_suggestions"
            self.refresh_session_view()
            return
        if self.store is None:
            self.memory_status_message = "Local store is unavailable."
            self.right_panel = "memory_suggestions"
            self.refresh_session_view()
            return
        self.start_memory_worker("suggestions", "memory_suggestions", self.memory_suggestions_job)

    def start_memory_worker(self, kind: str, panel: str, work: Any) -> None:
        """Start one background memory task without blocking playback controls."""

        self.memory_busy = True
        self.memory_worker_kind = kind
        self.right_panel = panel
        self.memory_status_message = "Memory learning in background... playback continues."
        self.refresh_session_view()
        self.log_event(self.memory_status_message)
        self.run_worker(
            work,
            name=f"memory-{kind}",
            group="memory",
            description=self.memory_status_message,
            exit_on_error=False,
            exclusive=True,
            thread=True,
        )

    def show_memory_task_busy(self, panel: str) -> None:
        """Tell the user an existing memory task is still running."""

        self.right_panel = panel
        self.memory_status_message = "Memory task already running. Playback continues."
        self.refresh_session_view()

    def consolidate_memory_job(self) -> MemoryWorkerResult:
        """Build evidence and consolidate memory profile off the TUI thread."""

        store = TonepathStore()
        try:
            evidence = build_memory_evidence(store)
            new_logs = evidence.get("new_memory_logs", [])
            if not isinstance(new_logs, list) or not new_logs:
                return MemoryWorkerResult(
                    kind="consolidate",
                    status_message="No new memory logs to consolidate.",
                    event_message="No new memory logs to consolidate. Current queue is unchanged.",
                )
            evidence_path = write_memory_evidence(evidence)
            profile_markdown = consolidate_memory_with_llm(evidence)
            save_consolidated_memory_profile(store, evidence, profile_markdown)
            return MemoryWorkerResult(
                kind="consolidate",
                status_message="Memory profile updated. Suggestions are still advisory until applied.",
                event_message=f"Memory profile updated from {evidence_path}. Current queue is unchanged.",
            )
        except RuntimeError as exc:
            message = f"Memory saved, but profile update failed: {exc}"
            return MemoryWorkerResult(kind="consolidate", status_message=message, event_message=message)
        finally:
            store.close()

    def memory_suggestions_job(self) -> MemoryWorkerResult:
        """Generate pending memory suggestions off the TUI thread."""

        store = TonepathStore()
        try:
            evidence = build_memory_evidence(store)
            evidence_path = write_memory_evidence(evidence)
            suggestions = memory_suggestions_from_llm(evidence)
            save_suggestions(evidence, suggestions, source="memory-llm")
            if suggestions:
                status = f"Generated {len(suggestions)} pending memory suggestion(s)."
            else:
                status = "No memory suggestions yet; more evidence is needed."
            return MemoryWorkerResult(
                kind="suggestions",
                status_message=status,
                event_message=f"Memory suggestions checked: {evidence_path}. Current queue is unchanged.",
            )
        except RuntimeError as exc:
            message = f"Memory suggestions failed: {exc}"
            return MemoryWorkerResult(kind="suggestions", status_message=message, event_message=message)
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
        self.memory_busy = False
        self.memory_worker_kind = None
        focus_suggestions = False
        if event.state == WorkerState.SUCCESS:
            result = worker.result
            if isinstance(result, MemoryWorkerResult):
                self.memory_status_message = result.status_message
                if result.kind == "suggestions":
                    self.load_memory_suggestions()
                    focus_suggestions = True
                self.log_event(result.event_message)
            else:
                self.memory_status_message = "Memory task finished, but returned an unreadable result."
                self.log_event(self.memory_status_message)
        elif event.state == WorkerState.ERROR:
            self.memory_status_message = f"Memory task failed: {worker.error}. Try the CLI memory command as a fallback."
            self.log_event(self.memory_status_message)
        else:
            self.memory_status_message = "Memory task was cancelled. Current queue is unchanged."
            self.log_event(self.memory_status_message)
        self.refresh_session_view()
        if (
            focus_suggestions and self.right_panel == "memory_suggestions"
            and not self.tool_screen_is_open() and not isinstance(self.focused, Input)
        ):
            self.query_one("#memory-suggestions", DataTable).focus()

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
            self.memory_status_message = "No pending memory suggestions to apply."
            self.refresh_memory_suggestions()
            return
        item = self.memory_suggestions[self.selected_memory_suggestion_index]
        try:
            result = apply_suggestion_group(self.store, str(item["id"]))
            count = len(result["applied"])
            noun = "change" if count == 1 else "changes"
            self.memory_status_message = f"Applied {count} {noun} for future requests. Rerun Request to use them."
        except RuntimeError as exc:
            self.memory_status_message = f"{exc} Please review the refreshed list."
        self.load_memory_suggestions()
        self.log_event(self.memory_status_message)
        self.refresh_session_view()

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
                dismiss_suggestion_group(str(item["id"]))
                self.memory_status_message = "Dismissed this suggestion. No preferences or playback changed."
            except (RuntimeError, OSError, ValueError) as exc:
                self.memory_status_message = f"Could not dismiss: {exc}"
            self.load_memory_suggestions()
            self.log_event(self.memory_status_message)
            self.refresh_session_view()
        elif event.button.id == "remove-preference" and self.right_panel == "memory_profile" and self.store is not None:
            rule = self.displayed_rules.get(self.selected_profile_rule_id)
            if rule is None:
                return
            payload = active_rule_payload(rule)
            description = f"{payload['scope']}: {suggestion_change(payload)}"
            self.push_screen(RemovePreferenceModal(description), partial(self.on_preference_removal, rule))

    def on_preference_removal(self, rule: ProfileRule, confirmed: bool | None) -> None:
        """Remove only the confirmed rule without touching the loaded session."""

        if not confirmed or self.store is None:
            return
        try:
            removed = self.store.delete_profile_rule(rule)
            self.memory_status_message = (
                "Preference removed; only future Requests change."
                if removed else "Preference changed or was removed. Review the refreshed list."
            )
        except sqlite3.Error as exc:
            self.memory_status_message = f"Could not remove preference: {exc}"
        self.log_event(self.memory_status_message)
        self.refresh_session_view()

    def action_toggle_events(self) -> None:
        """Expand or collapse the event log panel."""

        self.events_expanded = not self.events_expanded
        self.query_one("#event-log").set_class(self.events_expanded, "expanded")
        log = self.query_one("#event-log RichLog", RichLog)
        if self.events_expanded:
            log.focus()
            self.call_after_refresh(log.scroll_end, animate=False)
        elif log.has_focus:
            self.set_focus(None)
        self.apply_panel_titles()

    def action_focus_prompt(self) -> None:
        """Focus the prompt input bar."""

        if self.request_busy:
            self.request_prompt_interacted = True
        self.set_focus(self.query_one("#prompt-input", Input))

    def action_new_prompt(self) -> None:
        """Return to the prompt intake state."""

        self.cancel_request_planning()
        if self.playback is not None:
            self.playback.stop_current()
        self.runner = None
        self.playback_status = "Ready"
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.pulse_tick = 0
        prompt_input = self.query_one("#prompt-input", Input)
        prompt_input.value = ""
        self.render_intake()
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

    def apply_feedback(self, feedback_type: FeedbackType) -> bool:
        """Apply one feedback action to the active session."""

        if self.runner is None:
            self.log_event("No active session.")
            return False
        try:
            message = self.runner.apply_feedback(feedback_type)
        except (RuntimeError, OSError, ValueError, sqlite3.Error) as exc:
            self.log_event(f"Could not adjust this path: {exc}")
            return False
        self.log_event(message)
        if self.runner.session_id is not None and self.runner.store.history_enabled:
            self.log_event(profile_learning_hint())
        self.refresh_session_view()
        return True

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
        if track is None or not track.path.is_file():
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
    ) -> None:
        """Plan a Smart request off-thread while keeping the current path active."""

        if self.request_busy:
            self.request_status_message = "Request planning already running. Current playback continues."
            self.log_event(self.request_status_message)
            self.refresh_session_view()
            return
        cleaned = prompt.strip()
        if not cleaned or self.store is None:
            self.create_session(
                prompt,
                history_source_session_id=history_source_session_id,
            )
            return
        self.refresh_readiness()
        if readiness_blocks_session(self.readiness):
            self.create_session(
                cleaned,
                history_source_session_id=history_source_session_id,
            )
            return
        settings = config.load_config()
        if not self.llm_ready(settings):
            self.create_session(
                cleaned,
                history_source_session_id=history_source_session_id,
            )
            return
        self.pending_preferences = self.store.preference_snapshot()
        self.request_pending_prompt = cleaned
        self.request_prompt_interacted = False
        self.request_status_message = "Planning next path in background; current playback continues."
        prompt_input = self.query_one("#prompt-input", Input)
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
        """Parse one Smart request without touching TUI or SQLite state."""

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
            self.request_status_message = f"Request planning failed: {worker.error}. Current path is unchanged."
        elif state == WorkerState.CANCELLED:
            self.request_status_message = "Request planning was cancelled. Current path is unchanged."
        else:
            self.request_status_message = "Request planning returned an unreadable result. Current path is unchanged."
        self.log_event(self.request_status_message)
        self.refresh_session_view()

    def create_session(
        self,
        prompt: str,
        *,
        history_source_session_id: int | None = None,
    ) -> None:
        """Create a local session from a user prompt and refresh the TUI."""

        cleaned = prompt.strip()
        if not cleaned:
            self.log_event("Prompt is empty. Type a listening goal first.")
            self.query_one("#prompt-input", Input).focus()
            return
        if self.store is None:
            self.log_event("Local store is unavailable.")
            return
        self.refresh_readiness()
        if readiness_blocks_session(self.readiness):
            self.runner = None
            self.playback_status = "Needs setup"
            self.render_intake()
            self.log_event(f"Not ready for recommendations: {self.readiness}.")
            self.log_event(self.readiness_action)
            self.query_one("#prompt-input", Input).focus()
            return
        settings = config.load_config()
        preferences = self.store.preference_snapshot()
        plan, note = smart_plan_session(cleaned, settings)
        self.activate_session(
            RequestWorkerResult(
                prompt=cleaned,
                plan=plan,
                intent_note=note,
                history_source_session_id=history_source_session_id,
            ),
            preferences=preferences,
        )

    def activate_session(
        self, result: RequestWorkerResult, *, preferences: PreferenceSnapshot | None, preserve_prompt: bool = False
    ) -> None:
        """Persist and activate a completed request plan without autoplay."""

        if self.store is None:
            self.request_status_message = "Local store is unavailable. Current path is unchanged."
            self.log_event(self.request_status_message)
            self.refresh_session_view()
            return
        try:
            new_runner = SessionRunner(self.store, result.prompt, plan=result.plan, preferences=preferences)
        except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
            self.request_status_message = (
                f"Could not activate planned path: {exc}. Current path is unchanged."
            )
            self.log_event(self.request_status_message)
            self.refresh_session_view()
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
        self.playback_status = "Ready" if new_runner.queue else "No tracks"
        prompt_input = self.query_one("#prompt-input", Input)
        if not preserve_prompt:
            prompt_input.value = result.prompt
        if result.intent_note:
            self.log_event(result.intent_note)
        if not new_runner.queue:
            self.request_status_message = empty_path_guidance(self.store)
        elif result.history_source_session_id is None:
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

    def start_current_playback(self, mark_previous_skipped: bool = False) -> None:
        """Start playback for the current candidate if one exists."""

        if self.runner is None or self.playback is None:
            return
        candidate = self.runner.current()
        if candidate is None:
            self.playback_status = "Finished" if self.runner.queue else "No tracks"
            self.log_event("No current track to play.")
            self.refresh_session_view()
            return
        try:
            self.playback.replace(
                [candidate.track.path],
                session_id=self.runner.session_id,
                track_id=candidate.track.id if self.runner.session_id is not None else None,
                mark_current_skipped=mark_previous_skipped,
            )
        except RuntimeError as exc:
            self.log_event(str(exc))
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
        self.log_event(f"Playing: {fallback_track_label(candidate.track.title, candidate.track.path.name)}")
        self.ensure_playback_polling()
        self.refresh_session_view()

    def ensure_playback_polling(self) -> None:
        """Start a lightweight TUI-local poller for natural mpv exits."""

        if self.playback_timer is None:
            self.playback_timer = self.set_interval(0.5, self.poll_playback_finished)

    def poll_playback_finished(self) -> None:
        """Update local session state when mpv exits without an explicit stop."""

        if self.playback is None:
            return
        if not self.playback.finish_if_exited():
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
        if self.reaction_preview_track_id is not None:
            self.reaction_preview_track_id = None
            self.playback_status = "Ready" if self.runner is not None else "Stopped"
            self.live_playback_state = PlaybackState(False, False, None, None, None)
            self.pulse_tick = 0
            if isinstance(self.screen, DislikedTracksScreen):
                self.screen.set_preview_status(None, "Preview finished. The original path is still loaded.")
            self.refresh_session_view()
            return
        if self.runner is not None and self.playback_mode == "Repeat One":
            self.log_event("Repeating current track.")
            self.start_current_playback()
            return
        if self.runner is not None and self.playback_mode in {"Continue Path", "Repeat Path"}:
            if self.runner.move_next():
                self.log_event("Continuing to next track.")
                self.start_current_playback()
                return
            if self.playback_mode == "Repeat Path" and self.runner.move_to_start():
                self.log_event("Repeating path from the first track.")
                self.start_current_playback()
                return
        self.playback_status = "Finished"
        self.live_playback_state = PlaybackState(False, False, None, None, None)
        self.pulse_tick = 0
        self.log_event("Playback finished.")
        self.refresh_session_view()

    def read_playback_state_job(self, generation: int) -> PlaybackPollResult:
        """Read live mpv state without blocking the Textual event loop."""

        if self.playback is None:
            raise RuntimeError("No playback controller is active.")
        return PlaybackPollResult(generation=generation, state=self.playback.state())

    def finish_playback_state_worker(self, worker: Worker[Any], state: WorkerState) -> None:
        """Apply one background telemetry result without overreacting to a transient timeout."""

        self.playback_state_busy = False
        if self.playback_status not in {"Playing", "Paused"}:
            return
        if state == WorkerState.SUCCESS and isinstance(worker.result, PlaybackPollResult):
            result = worker.result
            if result.generation != self.playback_generation:
                return
            self.playback_poll_failures = 0
            self.live_playback_state = result.state
            self.playback_status = "Paused" if result.state.paused else "Playing"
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

        self.query_one("#now-playing", Static).update(self.now_playing_renderable())
        self.query_one("#status-bar", Static).update(self.status_bar_text())
        self.query_one("#command-bar", Static).update(self.command_bar_renderable())

    def refresh_session_view(self) -> None:
        """Refresh timeline, queue, why panel, and playback status."""

        if self.runner is None:
            self.render_intake()
            return

        self.apply_panel_titles()
        self.query_one("#status-bar", Static).update(self.status_bar_text())
        self.query_one("#timeline", Static).update(self.timeline_renderable())
        self.query_one("#now-playing", Static).update(self.now_playing_renderable())
        self.refresh_right_panel()
        self.query_one("#command-bar", Static).update(self.command_bar_renderable())
        self.refresh_queue()

    def refresh_queue(self) -> None:
        """Refresh the queue table."""

        if self.runner is None:
            return
        table = self.query_one("#queue", PlayerQueue)
        table.column_budget = table.size.width
        table.clear(columns=True)
        # Budget terminal cells, including both cell gutters and a vertical scrollbar.
        width = table.size.width - 2
        artist_width = min(32, width // 5) if width >= 88 else 0
        fit_width = 19 if width - artist_width >= 80 else 11
        columns = {"#": 3, "Phase": 11, "Track": 0}
        if artist_width:
            columns["Artist"] = artist_width
        columns.update(Fit=fit_width, You=3)
        if width >= 65:
            columns["Time"] = 6
        title_width = max(6, width - sum(columns.values()) - 2 * len(columns))
        columns["Track"] = title_width
        for label, cells in columns.items():
            table.add_column(label, width=cells)
        candidates = []
        current = self.runner.current()
        if current is not None:
            candidates.append(("now", current))
        candidates.extend((f"+{index}", candidate) for index, candidate in enumerate(self.runner.upcoming(), start=1))

        for position, candidate in candidates:
            current = position == "now"
            track = candidate.track
            title = fallback_track_label(track.title, track.path.name)
            cells = [
                queue_cell(queue_marker(position), current=current, align="center", palette=self.palette),
                queue_cell(candidate.phase.label, current=current, palette=self.palette),
                queue_cell(truncate(title, title_width), current=current, palette=self.palette),
            ]
            if artist_width:
                cells.append(queue_cell(truncate(display_artist(track), artist_width), current=current, palette=self.palette))
            fit = self.fit_label(candidate)
            if cell_len(fit) > fit_width:
                fit = fit.split()[0]
            cells.append(fit_cell(fit, current=current, palette=self.palette))
            cells.append(reaction_cell(self.track_reaction(track.id), current=current, palette=self.palette))
            if "Time" in columns:
                duration = format_clock(track.duration) if track.duration else "--:--"
                cells.append(queue_cell(duration, current=current, align="right", palette=self.palette))
            table.add_row(*cells)

    def timeline_text(self) -> str:
        """Return a compact path timeline for the current plan."""

        return self.timeline_renderable().plain

    def timeline_renderable(self) -> Text:
        """Return a styled path timeline with subtle phase color transitions."""

        if self.runner is None:
            return Text("Tonepath", style=f"bold {self.palette.primary}")
        plan = self.runner.active_plan()
        request = plan.request
        labels = [phase.label for phase in plan.phases]
        if labels and labels[-1] == request.target_state:
            labels = labels[:-1]
        parts = [request.source_state, *labels, request.target_state]
        text = Text()
        styles = [self.palette.warning, self.palette.primary, self.palette.secondary, self.palette.success]
        for index, part in enumerate(parts):
            if index:
                text.append("  ◇  ", style=self.palette.muted)
            text.append(part, style=f"bold {styles[min(index, len(styles) - 1)]}")
        if self.runner.current() is not None:
            timing = path_timing(plan, self.runner.queue)
            if text.cell_len + cell_len(timing) + 3 > self.size.width - 8:
                # The current phase stays visible in Now when only the endpoints fit.
                text = Text(request.source_state, style=f"bold {self.palette.warning}", no_wrap=True, overflow="ellipsis")
                text.append(" ◇ ", style=self.palette.muted)
                text.append(request.target_state, style=f"bold {self.palette.success}")
            text.append(f" · {timing}", style=f"bold {self.palette.primary}")
        return text

    def now_playing_text(self) -> str:
        """Return the now-playing panel text."""

        if self.runner is None:
            return "No active session."
        candidate = self.runner.current()
        if candidate is None:
            if self.runner.queue:
                return "End of path. Press < to go back or / for a new Request."
            return empty_path_guidance(self.store) if self.store is not None else "Queue is empty."
        features = self.store.get_features(candidate.track.id) if self.store is not None and candidate.track.id else None
        energy = "--" if features is None or features.energy is None else f"{features.energy:.2f}"
        loudness = "--" if features is None or features.loudness is None else f"{features.loudness:.1f} dBFS"
        bpm = bpm_text(features.bpm if features is not None else None)
        reaction = self.track_reaction(candidate.track.id)
        reaction_label = ""
        if reaction == "liked":
            reaction_label = " · ♥ Liked"
        elif reaction == "disliked":
            reaction_label = " · × Disliked"
        return "\n".join(
            [
                f"{self.playback_status} · {candidate.phase.label}{reaction_label}",
                truncate(fallback_track_label(candidate.track.title, candidate.track.path.name), self.size.width - 8),
                truncate(display_artist(candidate.track), self.size.width - 8),
                (
                    f"{self.pulse_text(features.energy if features is not None else None, features.arousal_estimate if features is not None else None)}"
                    f" · E {energy} · {bpm} BPM · {loudness}"
                ),
                f"{self.progress_text()} · vol {self.volume_text()}",
            ]
        )

    def track_reaction(self, track_id: int | None) -> TrackReaction | None:
        """Return one visible track reaction when local state is available."""

        if self.store is None or track_id is None:
            return None
        return self.store.get_track_reaction(track_id)

    def now_playing_renderable(self) -> Text:
        """Return styled now-playing content."""

        lines = self.now_playing_text().splitlines()
        text = Text()
        if not lines:
            return text
        text.append(playback_symbol(self.playback_status), style=f"bold {self.palette.primary}")
        text.append(" ", style=self.palette.primary)
        text.append(lines[0], style=f"bold {self.palette.primary}")
        for index, line in enumerate(lines[1:], start=1):
            text.append("\n")
            if index == 1:
                text.append(line, style=f"bold {self.palette.text}")
            elif index == 2:
                text.append(line, style=self.palette.muted)
            elif "▮" in line or "▯" in line or "━" in line:
                text.append(line, style=self.palette.primary)
            else:
                text.append(line, style=self.palette.muted)
        return text

    def progress_text(self) -> str:
        """Return the progress reported by the managed mpv process."""

        duration = self.live_playback_state.duration_sec
        elapsed = self.live_playback_state.position_sec
        if duration is None or duration <= 0 or elapsed is None:
            elapsed = duration = 0.0
            start = end = "--:--"
        else:
            elapsed = min(max(elapsed, 0.0), duration)
            start, end = format_clock(elapsed), format_clock(duration)
        # Reserve the Now margins, border, padding, both clocks and the volume.
        width = max(4, self.size.width - 8 - len(f"{start}  {end} · vol {self.volume_text()}"))
        return f"{start} {progress_bar(elapsed, duration, width)} {end}"

    def volume_text(self) -> str:
        """Return the volume reported by the managed mpv process."""

        volume = self.live_playback_state.volume
        return "--" if volume is None else f"{volume:.0f}%"

    def pulse_text(self, energy: float | None, arousal: float | None = None) -> str:
        """Return a decorative energy pulse, not a real-time audio spectrum."""

        base = energy if energy is not None else arousal
        if base is None:
            return "▁▁▁▁▁▁▁▁"
        level = min(max(base, 0.0), 1.0)
        return pulse_meter(level, self.pulse_tick if self.playback_status == "Playing" else 0)

    def why_panel_text(self) -> str:
        """Return a compact explanation preview for the right panel."""

        if self.right_panel == "help":
            return self.help_panel_text()
        if self.right_panel == "ai_assist":
            return self.ai_assist_panel_text()
        if self.right_panel == "details" and self.runner is not None:
            return self.runner.current_explanation()
        if self.runner is None:
            return "Why panel\n\nA verifiable explanation appears after Tonepath creates a listening path."
        candidate = self.runner.current()
        if candidate is None:
            return "Why panel\n\nNo current track."
        features = self.store.get_features(candidate.track.id) if self.store is not None and candidate.track.id else None
        energy = "unknown" if features is None or features.energy is None else f"{features.energy:.2f}"
        loudness = "unknown" if features is None or features.loudness is None else f"{features.loudness:.1f} dBFS"
        bpm = bpm_text(features.bpm if features is not None else None)
        vocalness = vocalness_text(features.vocalness if features is not None else None)
        unknowns = []
        if features is None or features.bpm is None:
            unknowns.append("BPM")
        if features is None or features.vocalness is None:
            unknowns.append("vocalness")
        unknown = "none" if not unknowns else " · ".join(unknowns)
        return "\n".join(
            [
                "Why",
                self.human_fit_text(candidate),
                *(f"At selection: {reason}" for reason in candidate.reasons if reason.startswith(PREFERENCE_REASON_PREFIXES)),
                "Evidence",
                f"Confidence {confidence_label(candidate.confidence)} · Energy {energy}",
                f"BPM {bpm} · Loudness {loudness}",
                f"Vocalness {vocalness}",
                f"Missing evidence: {unknown}",
            ]
        )

    def human_fit_text(self, candidate: CandidateScore) -> str:
        """Return a short user-facing explanation for the current candidate."""

        notes: list[str] = []
        caution = has_fit_caution(candidate)
        if any("conflicts with no-vocals" in reason or "vocal-heavy" in reason for reason in candidate.reasons):
            notes.append("may have more voice than requested")
        if any("overstimulating" in reason or "phase stimulation penalty" in reason for reason in candidate.reasons):
            notes.append("may be too stimulating for this phase")
        if any("semantic risk" in reason for reason in candidate.reasons):
            notes.append("has a calm-fit caution from local tags")
        if any("low-stimulation" in reason or "sleep/calm" in reason for reason in candidate.reasons):
            notes.append("was down-ranked by low-stimulation checks; suitability is not guaranteed")
        if any("vocalness feature supports" in reason for reason in candidate.reasons):
            notes.append("has low-vocal evidence")
        if any("uplift phase valence is low" in reason for reason in candidate.reasons):
            notes.append("may stay too low in mood for a gentle lift")
        elif any("uplift phase" in reason for reason in candidate.reasons):
            notes.append("has evidence supporting a gentle lift")
        if not notes:
            notes.append("matches this phase better than nearby candidates")
        verdict = "Selected with caution" if caution else "Selected"
        return f"{verdict} for {candidate.phase.label}; {'; '.join(notes[:2])}."

    def help_panel_text(self) -> str:
        """Return the full TUI keyboard help text."""

        return "\n".join(
            [
                "Help",
                "Playback",
                "Space / p  play / pause / resume",
                "Left/Right seek back / forward 10 seconds",
                "Up/Down    volume up / down 5%",
                ">          next track, no feedback",
                "<          previous track, no feedback",
                "x          stop playback",
                "m          playback mode",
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
                "Ctrl+O     memory notes panel (Control + letter o, not zero)",
                "Ctrl+S     save memory locally",
                "Ctrl+Enter save memory and update profile",
                "Ctrl+P     show memory profile",
                "Ctrl+G     view local suggestions",
                "g          generate with AI in Suggestions",
                "j / k      move suggestion selection",
                "Enter      apply selected suggestion",
                "Tab        focus Apply / Dismiss buttons; Enter activates",
                "Profile    active preferences below notes; Remove... asks confirmation",
                "i          AI Assist status",
                "e          expand/collapse events",
                "w          show full selection evidence",
                "PgUp/PgDn  scroll open details, help or events",
                "a / r      Codex audit / rerank preview",
                "/ / n      prompt / new request",
                "Esc        finish prompt editing without submitting, or return to the queue",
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
                "What it does: parse your listening intent.",
                "What it will not do: invent BPM, vocalness, tags, or track facts.",
                "Enable:",
                "uv run tonepath setup --preset smart --send-to-llm",
                "Check:",
                "uv run tonepath llm doctor",
            ]
        )

    def why_panel_renderable(self) -> Text:
        """Return styled explanation preview content."""

        text = Text()
        for line in self.why_panel_text().splitlines():
            if line in {"Why", "Help", "AI Assist"}:
                continue  # Already shown in the panel title.
            if line in {"Evidence", "Playback", "Feedback", "Tools", "Theme"} or line.startswith("Missing evidence"):
                if text:
                    text.append("\n")
                if line == "Evidence":
                    style = self.palette.secondary
                elif line.startswith("Missing evidence"):
                    style = self.palette.muted
                else:
                    style = self.palette.primary
                text.append(line, style=f"bold {style}")
                continue
            if text:
                text.append("\n")
            if "caution" in line or "risk" in line:
                style = self.palette.warning
            elif line.startswith("Confidence") or line.startswith("BPM") or line.startswith("Vocalness"):
                style = self.palette.muted
            else:
                style = self.palette.text
            text.append(line, style=style)
        return text

    def render_intake(self) -> None:
        """Render the no-session intake state."""

        self.refresh_readiness()
        if readiness_blocks_session(self.readiness):
            guidance = f"Library is not ready: {self.readiness}. {self.readiness_action}"
        elif not self.model_runtime_ready:
            guidance = "Ready for playback. Better vocalness is available after `uv run tonepath models setup essentia-tf`."
        else:
            guidance = "Ready for playback. How are you feeling? What should music help you become?"
        self.apply_panel_titles()
        self.query_one("#status-bar", Static).update(self.status_bar_text(extra="Enter to plan"))
        self.query_one("#timeline", Static).update("No session yet · feeling → path → feedback → memory")
        self.query_one("#command-bar", Static).update(self.command_bar_renderable())
        self.query_one("#now-playing", Static).update(
            Text.assemble(
                ("● No session yet\n", f"bold {self.palette.primary}"),
                (f"{guidance}\n", self.palette.text),
                ("Example:\n", self.palette.muted),
                (PROMPT_PLACEHOLDER, self.palette.primary),
            )
        )
        self.refresh_right_panel()
        table = self.query_one("#queue", DataTable)
        table.clear(columns=False)

    def fit_label(self, candidate: CandidateScore) -> str:
        """Return a short queue label that explains candidate fit at a glance."""

        features = self.store.get_features(candidate.track.id) if self.store is not None and candidate.track.id else None
        labels: list[str] = []
        if has_fit_caution(candidate):
            labels.append("caution")
        if any("vocalness feature supports" in reason for reason in candidate.reasons):
            labels.append("low-vocal")
        if any("low-stimulation" in reason or "sleep/calm" in reason for reason in candidate.reasons):
            labels.append("checked")
        if any("uplift phase" in reason for reason in candidate.reasons) and not any("valence is low" in reason for reason in candidate.reasons):
            labels.append("uplift")
        if features is None:
            labels.append("low-info")
        elif (features.energy is not None and features.energy >= 0.65) or (features.bpm is not None and features.bpm >= 140.0):
            labels.append("high-energy")
        if not labels:
            labels.append("fit")
        return " ".join(labels[:2])

    def library_count(self) -> int:
        """Return the number of scanned tracks available to the TUI."""

        return self.library_status.tracks if self.library_status is not None else 0

    def missing_feature_count(self) -> int:
        """Return the number of tracks without analyzed features."""

        self.refresh_readiness()
        if self.library_status is None:
            return 0
        return self.library_status.missing_features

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

    def privacy_text(self) -> str:
        """Return local mode, readiness, and external-capability status lines."""

        settings = config.load_config()
        llm_state = self.llm_status_label(settings)
        model_state = "Model Ready" if self.model_runtime_ready else "Model Missing"
        codex_state = "Codex Available" if shutil.which("codex") else "Codex Optional"
        return "\n".join(
            [
                f"✓ {self.experience_label()}",
                f"✓ {self.readiness}",
                f"✓ {model_state}",
                f"✓ {llm_state}",
                f"✓ {codex_state}",
            ]
        )

    def llm_status_label(self, settings: config.TonepathConfig) -> str:
        """Return a redacted LLM status for the mode/privacy badge."""

        if not settings.privacy.send_to_llm:
            return "AI Assist Off"
        try:
            provider = provider_config()
        except ValueError:
            return "AI Assist Provider Invalid"
        return f"AI Assist Ready: {provider.provider}" if provider.configured else f"AI Assist Missing Key: {provider.provider}"

    def status_bar_text(self, extra: str | None = None) -> str:
        """Return a compact session status line."""

        settings = config.load_config()
        llm_state = self.status_ai_label(settings)
        model_state = "Model ✓" if self.model_runtime_ready else "Model missing"
        if self.setup_prepare_busy:
            extra = "Preparing library"
        elif self.request_busy:
            extra = "Planning next path"
        parts = [
            "TONEPATH",
            self.playback_mode,
            self.experience_label(),
            model_state,
            llm_state,
            f"{self.library_count()} tracks",
        ]
        if extra:
            parts.insert(3, extra)
        return " · ".join(parts)

    def command_bar_renderable(self) -> Text:
        """Return the persistent player command bar."""

        commands = [
            ("Space", {"Playing": "Pause", "Paused": "Resume"}.get(self.playback_status, "Play")),
            (">", "Next"),
            ("s", "Skip"),
            ("l", "Like"),
            ("u", "Dislike"),
            ("w", "Why"),
            ("<", "Prev"),
            ("m", "Mode"),
            ("Ctrl+L", "History"),
            ("d", "Data"),
            ("Ctrl+O", "Memory"),
            ("t", "Theme"),
        ]
        if not config.config_path().exists() or readiness_blocks_session(self.readiness):
            commands.insert(0, ("c", "Setup"))
        if self.store is not None and self.store.list_track_reactions("disliked"):
            commands.insert(5, ("h", "Disliked"))
        if self.check_action("save_memory", ()):
            commands.insert(0, ("Ctrl+S", "Save"))
            commands.insert(1, ("Ctrl+Enter", "Save+Learn"))
            commands.insert(2, ("Ctrl+O", "Memory"))
        elif self.right_panel == "memory_suggestions":
            if isinstance(self.focused, DataTable) and self.focused.id == "memory-suggestions":
                commands.insert(0, ("Enter", "Apply"))
                commands.insert(1, ("j/k", "Move"))
            commands.insert(0, ("Tab", "Review controls"))
        if getattr(self.focused, "id", None) == "prompt-input":
            commands.insert(0, ("Enter", "Submit"))
            commands.insert(1, ("Esc", "Done"))
            commands.insert(2, ("Ctrl+Q", "Quit"))
        text = Text(no_wrap=True, overflow="ellipsis")
        # Keep shortcuts whole and reserve the final slot for Help.
        available = self.size.width
        for key, label in dict(commands + [("?", "Help")]).items():
            needed = len(key) + len(label) + 3 + bool(text)
            if key != "?" and text.cell_len + needed + len("  ?  Help") > available:
                continue
            if text:
                text.append(" ")
            text.append(f" {key} ", style=f"bold {self.palette.background} on {self.palette.primary}")
            text.append(f" {label}", style=f"bold {self.palette.text}")
        return text

    def status_ai_label(self, settings: config.TonepathConfig) -> str:
        """Return a compact AI Assist label for the status bar."""

        if not settings.privacy.send_to_llm:
            return "AI off"
        try:
            provider = provider_config()
        except ValueError:
            return "AI invalid"
        return f"AI {provider.provider}" if provider.configured else f"AI key missing: {provider.provider}"

    def experience_label(self) -> str:
        """Return the active normal-user experience label."""

        return config.load_config().experience.mode.title()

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

    def latest_codex_summary(self) -> str | None:
        """Return the first line of the newest matching Codex rerank preview."""

        preview = self.latest_codex_preview()
        return None if preview is None else preview[0]

    def show_empty_library(self) -> None:
        """Render setup guidance when no local tracks are available."""

        self.query_one("#timeline", Static).update("Tonepath: setup required")
        self.playback_status = "No tracks"
        self.query_one("#status-bar", Static).update(self.status_bar_text(extra="setup required"))
        self.query_one("#prompt-input", Input).value = ""
        self.query_one("#now-playing", Static).update(
            "No tracks in the current library.\n\nPress c to check music folders in Setup, then choose Prepare Library."
        )
        self.refresh_right_panel()
        self.query_one("#command-bar", Static).update(self.command_bar_renderable())
        self.log_event("No scanned tracks in the current library.")

    def log_event(self, message: str) -> None:
        """Append an event to the bottom log panel."""

        summary = Text("e Events  ", style=f"bold {self.palette.secondary}", no_wrap=True, overflow="ellipsis")
        summary.append(" ".join(message.splitlines()))
        self.query_one("#event-summary", Static).update(summary)
        self.query_one("#event-log RichLog", RichLog).write(message)

    def apply_panel_titles(self) -> None:
        """Apply stable panel titles to the TUI widgets."""

        self.query_one("#now-playing", Static).border_title = "Now"
        self.query_one("#queue", DataTable).border_title = "Queue"
        titles = {"why": "Why this track · w Details", "details": "Why · Esc Back", "help": "Help · Esc Back", "ai_assist": "AI Assist · Esc Back"}
        self.query_one("#why-panel").border_title = titles.get(self.right_panel, "Why")
        memory_input = self.query_one("#memory-input", TextArea)
        memory_input.border_title = "Memory"
        memory_input.border_subtitle = self.memory_status_message if self.right_panel == "memory" else ""
        self.query_one("#memory-profile", Static).border_title = "Memory Profile"
        self.query_one("#memory-suggestions", DataTable).border_title = "Suggestions · g Generate with AI"
        self.query_one("#event-log").border_title = "Events · e Close"
        self.query_one("#prompt-input", Input).border_title = "Request"
        self.query_one("#timeline", Static).border_title = "Path"

    def show_right_panel(self) -> None:
        """Show only the widget backing the active right-panel mode."""

        memory_input = self.query_one("#memory-input", TextArea)
        if self.right_panel != "memory" and bool(getattr(memory_input, "display", False)):
            self.memory_draft = memory_input.text
        self.query_one("#body").set_class(self.right_panel != "why", "reading")
        self.query_one("#why-panel").display = self.right_panel in {"why", "details", "help", "ai_assist"}
        memory_input.display = self.right_panel == "memory"
        self.query_one("#memory-profile", Static).display = self.right_panel == "memory_profile"
        self.query_one("#memory-suggestions", DataTable).display = self.right_panel == "memory_suggestions"
        profile = self.right_panel == "memory_profile"
        suggestions = self.right_panel == "memory_suggestions"
        self.query_one("#profile-rules", DataTable).display = profile
        self.query_one("#preference-detail", Static).display = profile or (suggestions and bool(self.memory_suggestions))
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
            if bool(getattr(memory_input, "has_focus", False)):
                self.memory_draft = memory_input.text
            elif memory_input.text != self.memory_draft:
                memory_input.load_text(self.memory_draft)
        elif self.right_panel == "memory_profile":
            self.query_one("#memory-profile", Static).update(self.memory_profile_renderable())
            self.refresh_profile_rules()
        elif self.right_panel == "memory_suggestions":
            self.refresh_memory_suggestions()

    def sync_memory_draft(self) -> None:
        """Copy the current memory text area content into app state."""

        try:
            self.memory_draft = self.query_one("#memory-input", TextArea).text
        except Exception:
            return

    def save_memory_draft(self, allow_empty: bool = False) -> bool:
        """Persist the current memory draft to local memory logs."""

        self.sync_memory_draft()
        body = self.memory_draft.strip()
        if not body:
            if not allow_empty:
                self.memory_status_message = "Tree-hole draft is empty."
                self.right_panel = "memory"
                self.log_event(self.memory_status_message)
                self.refresh_session_view()
            return False
        try:
            record = add_memory_log(body, source="tui")
        except (OSError, ValueError) as exc:
            self.memory_status_message = str(exc)
            self.right_panel = "memory"
            self.log_event(self.memory_status_message)
            self.refresh_session_view()
            return False
        self.memory_draft = ""
        self.query_one("#memory-input", TextArea).load_text("")
        self.log_event(f"Memory saved: {record['id']}. Current queue is unchanged.")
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

    def memory_profile_renderable(self) -> Text:
        """Return styled memory profile text plus current TUI status."""

        text = Text()
        if self.memory_status_message:
            text.append("Status\n", style=f"bold {self.palette.primary}")
            text.append(f"{self.memory_status_message}\n\n", style=self.palette.text)
        text.append(memory_profile_text(), style=self.palette.text)
        return text

    def refresh_profile_rules(self) -> None:
        """Show active, removable preferences separately from editable Memory notes."""

        table = self.query_one("#profile-rules", DataTable)
        table.border_title = "Active preferences"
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
            table.add_row(Text(f"{payload['scope']}: {suggestion_change(payload)}"), key=str(rule.id), height=None)
        if rules:
            table.move_cursor(row=ids.index(self.selected_profile_rule_id))
        self.query_one("#remove-preference", Button).disabled = not rules
        self.refresh_preference_detail()

    def refresh_preference_detail(self) -> None:
        """Show the selected review item without hiding its full rationale."""

        detail = "No active preferences. Memory notes do not directly control recommendations."
        if self.right_panel == "memory_profile" and self.store is not None:
            rule = self.displayed_rules.get(self.selected_profile_rule_id)
            if rule is not None:
                payload = active_rule_payload(rule)
                detail = f"Future Requests only · {payload['scope']}\nWhy: {payload['rationale'] or rule.key}"
        elif self.right_panel == "memory_suggestions":
            items = self.memory_suggestions
            if items:
                item = items[min(self.selected_memory_suggestion_index, len(items) - 1)]
                detail = f"Apply changes future Requests only.\nWhy: {item['rationale']}"
            else:
                detail = self.memory_status_message or "No pending suggestions."
        self.query_one("#preference-detail", Static).update(Text(detail))

    def load_memory_suggestions(self) -> None:
        """Load pending profile suggestions for the TUI memory panel."""

        self.memory_suggestions = [
            {
                "id": group["group_id"],
                "scope": group["scope"],
                "confidence": group["confidence"],
                "rationale": group["rationale"],
                "changes": group["changes"],
            }
            for group in pending_suggestion_groups()
        ]
        self.selected_memory_suggestion_index = min(
            self.selected_memory_suggestion_index, max(0, len(self.memory_suggestions) - 1)
        )

    def preference_column_width(self, table: DataTable) -> int:
        """Reserve column padding and scrollbar space before the panel is revealed."""

        pane_width = self.query_one("#right-pane").content_size.width
        if self.default_screen.has_class("narrow"):
            pane_width = self.size.width - 2
        return max(16, pane_width - table.styles.gutter.width - 4)

    def refresh_memory_suggestions(self) -> None:
        """Render memory-derived suggestions in the right-panel table."""

        table = self.query_one("#memory-suggestions", DataTable)
        table.clear(columns=True)
        table.add_column("Future Requests", width=self.preference_column_width(table))
        items = self.memory_suggestions
        self.query_one("#apply-suggestion", Button).disabled = not items
        self.query_one("#dismiss-suggestion", Button).disabled = not items
        self.refresh_preference_detail()
        if not items:
            message = self.memory_status_message or "No pending memory suggestions."
            table.add_row(queue_cell(message, palette=self.palette), height=None)
            return
        for index, item in enumerate(items):
            changes = item["changes"]
            noun = "change" if len(changes) == 1 else "changes"
            heading = f"{index + 1}. {item['scope']} · {len(changes)} {noun} · {item['confidence']} confidence"
            lines = [heading, *(f"• {change}" for change in changes)]
            table.add_row(queue_cell("\n".join(lines), palette=self.palette), key=str(item["id"]), height=None)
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


def queue_marker(position: str) -> str:
    """Return a compact queue marker for the current and upcoming tracks."""

    if position == "now":
        return "▶"
    return position.replace("+", "")


def queue_cell(value: str, current: bool = False, align: str | None = None, palette: TonepathPalette | None = None) -> Text:
    """Return a styled queue table cell."""

    active_palette = palette or PALETTE_BY_KEY["warmline"]
    style = f"bold {active_palette.primary}" if current else active_palette.muted
    return Text(value, style=style, justify=align)


def fit_cell(value: str, current: bool = False, palette: TonepathPalette | None = None) -> Text:
    """Return a queue fit label with compact semantic color coding."""

    active_palette = palette or PALETTE_BY_KEY["warmline"]
    text = Text(justify=None)
    labels = value.split()
    for index, label in enumerate(labels):
        if index:
            text.append(" ")
        style = fit_label_style(label, active_palette, current=current)
        text.append(label, style=style)
    return text


def reaction_cell(
    reaction: TrackReaction | None,
    current: bool = False,
    palette: TonepathPalette | None = None,
) -> Text:
    """Render a stable personal reaction independently from fit evidence."""

    active_palette = palette or PALETTE_BY_KEY["warmline"]
    if reaction == "liked":
        return Text("♥", style=f"bold {active_palette.success}", justify="center")
    if reaction == "disliked":
        return Text("×", style=f"bold {active_palette.warning}", justify="center")
    style = f"bold {active_palette.primary}" if current else active_palette.muted
    return Text("", style=style, justify="center")


def has_fit_caution(candidate: CandidateScore) -> bool:
    """Use the same caution signals for Queue and Why."""

    markers = ("semantic risk", "penalty", "valence is low", "vocal-heavy", "overstimulating", "conflicts with no-vocals")
    return any(marker in reason for reason in candidate.reasons for marker in markers)


def fit_label_style(label: str, palette: TonepathPalette, current: bool = False) -> str:
    """Return the rich style for a compact queue fit label."""

    prefix = "bold " if current else ""
    if label == "caution" or label == "high-energy":
        return f"{prefix}{palette.warning}"
    if label in {"low-vocal", "checked"}:
        return f"{prefix}{palette.secondary}"
    if label == "uplift":
        return f"{prefix}{palette.success}"
    if label == "low-info":
        return f"{prefix}{palette.muted}"
    return f"{prefix}{palette.primary if current else palette.text}"


def playback_symbol(status: str) -> str:
    """Return a stable text-friendly playback symbol."""

    if status == "Playing":
        return "●"
    if status == "Paused":
        return "Ⅱ"
    if status in {"Stopped", "Finished"}:
        return "■"
    if status.startswith("Need") or status == "No tracks":
        return "!"
    return "○"


def format_clock(seconds: float) -> str:
    """Return a compact m:ss clock label."""

    total = max(int(seconds), 0)
    minutes, remainder = divmod(total, 60)
    return f"{minutes}:{remainder:02d}"


def progress_bar(elapsed: float, duration: float, width: int = 12) -> str:
    """Return a fixed-width progress bar for reported playback progress."""

    if duration <= 0:
        return "─" * width
    ratio = min(max(elapsed / duration, 0.0), 1.0)
    filled = min(max(round(ratio * width), 0), width)
    return "━" * filled + "─" * (width - filled)


def pulse_meter(level: float, tick: int, width: int = 8) -> str:
    """Return a subtle animated energy pulse indicator."""

    glyphs = ("▁", "▂", "▃", "▄", "▅", "▆")
    bounded = min(max(level, 0.0), 1.0)
    peak = min(max(round(bounded * (len(glyphs) - 1)), 1), len(glyphs) - 1)
    values = []
    for index in range(width):
        wave = (index + tick) % 4
        offset = 1 if wave in {1, 2} else 0
        values.append(glyphs[min(peak + offset, len(glyphs) - 1)])
    return "".join(values)


def bpm_text(bpm: float | None) -> str:
    """Return a compact BPM label without inventing missing tempo."""

    if bpm is None:
        return "unknown"
    return f"{bpm:.0f}"


def vocalness_text(vocalness: float | None) -> str:
    """Return a compact vocalness label without inventing missing vocals."""

    if vocalness is None:
        return "unknown"
    return f"{vocalness:.2f}"


def energy_meter(energy: float | None) -> str:
    """Return a five-step static energy strip."""

    if energy is None:
        return "▯▯▯▯▯"
    filled = min(max(round(energy * 5), 0), 5)
    return "▮" * filled + "▯" * (5 - filled)


def confidence_label(confidence: str) -> str:
    """Return a compact confidence label for narrow queue cells."""

    if confidence == "medium":
        return "med"
    return confidence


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
