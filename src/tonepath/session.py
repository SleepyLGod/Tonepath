"""Stateful session runtime for Tonepath."""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import replace

from tonepath.db import TonepathStore
from tonepath.display import measure_path
from tonepath.explanation import explain_candidate
from tonepath.models import (
    PREFERENCE_REASON_PREFIXES,
    CandidateScore,
    FeedbackType,
    PreferenceSnapshot,
    SessionPhase,
    SessionPlan,
    TrackReaction,
)
from tonepath.planner import plan_session
from tonepath.scanner import audio_fingerprint
from tonepath.selector import select_path


class SessionRunner:
    """Run a mutable listening session over the deterministic selector."""

    def __init__(
        self,
        store: TonepathStore,
        prompt: str,
        limit_per_phase: int | None = None,
        plan: SessionPlan | None = None,
        *,
        preferences: PreferenceSnapshot | None = None,
        initial_queue: tuple[CandidateScore, ...] | None = None,
        save_history: bool = True,
    ) -> None:
        self.store = store
        self.prompt = prompt
        self.limit_per_phase = limit_per_phase
        self.base_plan = plan or plan_session(prompt)
        self.preferences = (
            store.preference_snapshot() if preferences is None
            else preferences.after_reset(store.preference_generation())
        )
        self.session_id = store.save_session(self.base_plan) if save_history else None
        self.current_index = 0
        self.energy_delta = 0.0
        self.force_no_vocals = self.base_plan.request.no_vocals
        self.queue = (
            list(initial_queue) if initial_queue is not None
            else select_path(store, self.active_plan(), limit_per_phase=limit_per_phase, preferences=self.preferences)
        )
        self.store.replace_session_queue(self.session_id, self.queue)

    def discard_erased_preferences(self) -> None:
        """Keep playback order, but never re-save personal reasons after a privacy reset."""

        current = self.preferences.after_reset(self.store.preference_generation())
        if current is self.preferences:
            return
        self.preferences = current
        self.queue = [
            replace(item, reasons=tuple(r for r in item.reasons if not r.startswith(PREFERENCE_REASON_PREFIXES)))
            for item in self.queue
        ]

    def active_plan(self) -> SessionPlan:
        """Return the current plan after session-level feedback adjustments."""

        phases = tuple(self.adjust_phase(phase) for phase in self.base_plan.phases)
        request = replace(self.base_plan.request, no_vocals=self.force_no_vocals)
        return SessionPlan(request=request, phases=phases)

    def current(self, *, refresh_path: bool = False) -> CandidateScore | None:
        """Return the current candidate if one exists."""

        self.discard_erased_preferences()
        if self.current_index >= len(self.queue):
            return None
        candidate = self.queue[self.current_index]
        track = candidate.track
        if refresh_path and track.id is not None and track.audio_hash:
            indexed = self.store.get_track(track.id)
            if indexed and indexed.path != track.path and indexed.audio_hash == track.audio_hash:
                candidate = replace(candidate, track=replace(track, path=indexed.path))
        return candidate

    def upcoming(self, limit: int | None = None) -> list[CandidateScore]:
        """Return upcoming candidates after the current track."""

        start = min(self.current_index + 1, len(self.queue))
        return self.queue[start : None if limit is None else start + limit]

    def move_next(self) -> bool:
        """Move to the next candidate without recording feedback."""

        if self.current_index + 1 >= len(self.queue):
            return False
        self.current_index += 1
        return True

    def move_previous(self) -> bool:
        """Move to the previous candidate without recording feedback."""

        if self.current_index <= 0:
            return False
        self.current_index -= 1
        return True

    def move_to_start(self) -> bool:
        """Move to the first candidate without recording feedback."""

        if not self.queue:
            return False
        self.current_index = 0
        return True

    def current_explanation(self) -> str:
        """Return an auditable explanation for the current track."""

        candidate = self.current()
        if candidate is None:
            return "No current track. Run `tonepath scan` first."
        return explain_candidate(self.store, candidate)

    def _check_recording(self, candidate: CandidateScore) -> None:
        track = candidate.track
        if track.id is None:
            return
        indexed = self.store.get_track(track.id)
        if track.audio_hash:
            matches = (
                indexed is not None
                and indexed.audio_hash in (None, track.audio_hash)
                and audio_fingerprint(indexed.path) == track.audio_hash
            )
        else:
            matches = indexed is not None and indexed.file_hash == track.file_hash
        if not matches:
            raise RuntimeError("Recording changed. Run the Request again before giving feedback.")

    def apply_feedback(self, feedback_type: FeedbackType) -> str:
        """Record feedback and update subsequent recommendations."""

        if feedback_type == "like":
            return self.toggle_track_reaction("liked")

        candidate = self.current()
        if candidate is None:
            raise RuntimeError("No current track to adjust.")
        self._check_recording(candidate)
        if not self.store.history_enabled:
            self.session_id = None

        previous_adjustments = (self.energy_delta, self.force_no_vocals)
        if feedback_type == "skip":
            message = "Skipped"
        elif feedback_type == "no-vocals":
            self.force_no_vocals = True
            message = "Avoid vocals"
        elif feedback_type == "too-loud":
            self.energy_delta = max(self.energy_delta - 0.15, -0.35)
            message = "Lower energy target"
        elif feedback_type == "too-slow":
            self.energy_delta = min(self.energy_delta + 0.1, 0.3)
            message = "Higher energy target"
        else:
            raise ValueError(f"Unsupported feedback type: {feedback_type}")
        try:
            self.rebuild_future(feedback=(feedback_type, candidate.track.id))
        except (RuntimeError, OSError, ValueError, sqlite3.Error):
            self.energy_delta, self.force_no_vocals = previous_adjustments
            raise
        if feedback_type == "skip":
            self.current_index += 1
        return message

    def toggle_track_reaction(self, reaction: TrackReaction) -> str:
        """Toggle a stable reaction without changing the active path."""

        candidate = self.current()
        if candidate is None or candidate.track.id is None:
            raise RuntimeError("No current track to react to.")
        self._check_recording(candidate)
        current = self.store.get_track_reaction(candidate.track.id)
        if current == reaction:
            self.store.clear_track_reaction(candidate.track.id)
            return "Reaction cleared."
        self.store.set_track_reaction(candidate.track.id, reaction)
        if reaction == "liked":
            return "Liked; future Requests will remember this track."
        return "Disliked; future Requests will hide this track."

    def rebuild_future(self, *, feedback: tuple[FeedbackType, int | None] | None = None) -> None:
        """Re-select upcoming tracks while keeping already reached tracks stable."""

        self.discard_erased_preferences()
        keep = self.queue[: self.current_index + 1]
        used_ids = {candidate.track.id for candidate in keep if candidate.track.id is not None}
        # Skip keeps its slot limit. Only adjustments can recover lost listening time.
        active_plan = self.active_plan()
        upcoming = self.upcoming()
        slots = Counter(item.phase.label for item in upcoming)
        energy_feedback = None
        previous_error = None
        if upcoming and feedback and feedback[0] != "skip":
            previous_error = measure_path(active_plan, self.queue).difference_sec
            if feedback[0] in ("too-loud", "too-slow"):
                energy_feedback = (feedback[0], upcoming)
        future = select_path(
            self.store,
            active_plan,
            base_plan=self.base_plan,
            energy_feedback=energy_feedback,
            previous_error_sec=previous_error,
            limit_per_phase=self.limit_per_phase,
            remaining_slots=slots,
            elapsed_sec=sum(item.track.duration or 0 for item in keep),
            excluded_track_ids=used_ids,
            preferences=self.preferences,
        )
        new_queue = [*keep, *future]
        self.store.replace_session_queue(self.session_id, new_queue, feedback=feedback)
        self.queue = new_queue

    def adjust_phase(self, phase: SessionPhase) -> SessionPhase:
        """Apply session feedback constraints to one phase."""

        energy = min(max(phase.target_energy + self.energy_delta, 0.0), 1.0)
        vocal_policy = "avoid" if self.force_no_vocals else phase.vocal_policy
        return replace(phase, target_energy=energy, vocal_policy=vocal_policy)
