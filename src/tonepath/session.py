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
from tonepath.scanner import file_available, recording_matches_file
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
        require_tags: bool | None = None,
        save_history: bool = True,
    ) -> None:
        self.store = store
        self.prompt = prompt
        self.limit_per_phase = limit_per_phase
        self.require_tags = require_tags
        self.base_plan = plan or plan_session(prompt)
        self.preferences = (
            store.preference_snapshot() if preferences is None
            else preferences.after_reset(store.preference_generation())
        )
        self.current_index = 0
        self.energy_delta = 0.0
        self.force_no_vocals = self.base_plan.request.no_vocals
        self.queue = (
            list(initial_queue) if initial_queue is not None
            else select_path(
                store, self.active_plan(), limit_per_phase=limit_per_phase,
                preferences=self.preferences, require_tags=self.require_tags,
            )
        )
        self.session_id = store.save_session(self.base_plan, self.queue) if save_history and self.queue else None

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
        return self._verified_candidate(candidate) if refresh_path else candidate

    def upcoming(self, limit: int | None = None) -> list[CandidateScore]:
        """Return upcoming candidates after the current track."""

        start = min(self.current_index + 1, len(self.queue))
        return self.queue[start : None if limit is None else start + limit]

    def move_next(self) -> bool:
        """Move to the next candidate without recording feedback."""

        return self.move_to_available(self.current_index + 1) is not None

    def move_previous(self) -> bool:
        """Move to the previous candidate without recording feedback."""

        return self.move_to_available(self.current_index - 1, direction=-1) is not None

    def move_to_available(self, start: int, direction: int = 1, *, wrap: bool = False) -> int | None:
        """Return the number bypassed, or leave the cursor unchanged if none are accessible."""

        for offset in range(len(self.queue)):
            index = start + offset * direction
            if wrap:
                index %= len(self.queue)
            elif not 0 <= index < len(self.queue):
                break
            track = self.queue[index].track
            indexed = self.store.matching_track(track) if track.id is not None else None
            # Follow a verified move. Playback still checks the recording itself.
            if file_available((indexed or track).path):
                self.current_index = index
                return offset
        return None

    def current_explanation(self) -> str:
        """Return an auditable explanation for the current track."""

        candidate = self.current()
        if candidate is None:
            return "No current track. Run `tonepath scan` first."
        return explain_candidate(self.store, candidate)

    def _verified_candidate(self, candidate: CandidateScore) -> CandidateScore:
        track = candidate.track
        indexed = self.store.matching_track(track) if track.id is not None else track
        if indexed is not None:
            if indexed.path != track.path:
                track = replace(track, path=indexed.path)
                candidate = replace(candidate, track=track)
            if not file_available(track.path):
                raise RuntimeError("File unavailable. Reconnect the drive or restore access, then retry.")
            if recording_matches_file(track):
                return candidate
        raise RuntimeError("Recording changed or missing. Run tonepath scan or a new Request.")

    def apply_feedback(self, feedback_type: FeedbackType) -> str:
        """Record feedback and update subsequent recommendations."""

        if feedback_type == "like":
            return self.toggle_track_reaction("liked")

        candidate = self.current(refresh_path=True)
        if candidate is None:
            raise RuntimeError("No current track to adjust.")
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

        candidate = self.current(refresh_path=True)
        if candidate is None or candidate.track.id is None:
            raise RuntimeError("No current track to react to.")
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
        # Keep audio identity across replacements and matching IDs for legacy indexes.
        played_audio = {item.track.audio_hash for item in keep if item.track.audio_hash}
        used_ids = {
            item.track.id for item in keep
            if item.track.id is not None and self.store.matching_track(item.track)
        }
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
            played_audio=played_audio,
            preferences=self.preferences,
            require_tags=self.require_tags,
        )
        new_queue = [*keep, *future]
        if not self.store.replace_session_queue(self.session_id, new_queue, feedback=feedback):
            self.session_id = None
        self.queue = new_queue

    def adjust_phase(self, phase: SessionPhase) -> SessionPhase:
        """Apply session feedback constraints to one phase."""

        energy = min(max(phase.target_energy + self.energy_delta, 0.0), 1.0)
        vocal_policy = "avoid" if self.force_no_vocals else phase.vocal_policy
        return replace(phase, target_energy=energy, vocal_policy=vocal_policy)
