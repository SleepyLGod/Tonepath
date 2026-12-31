"""Playback lifecycle management for Tonepath."""

from __future__ import annotations

import fcntl
import sqlite3
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from tonepath import config
from tonepath.db import CURRENT_MPV_IPC_PATH_KEY, CURRENT_MPV_PID_KEY, CURRENT_PLAY_ID_KEY, TonepathStore
from tonepath.playback import MpvAdapter, MpvCommandError, PlaybackControlError, pid_running


EXTERNAL_STOP = "external-stop"


@dataclass(frozen=True)
class PlaybackState:
    """Live state reported by the managed mpv process."""

    playing: bool
    paused: bool
    position_sec: float | None
    duration_sec: float | None
    volume: float | None


class PlaybackController:
    """Own Tonepath-managed playback process state."""

    def __init__(self, store: TonepathStore, adapter: MpvAdapter | None = None) -> None:
        self.store = store
        self.adapter = adapter or MpvAdapter()
        self.process: subprocess.Popen[bytes] | None = None
        self.ipc_path: Path | None = None
        self.volume = 100.0

    @contextmanager
    def _handoff(self) -> Iterator[None]:
        # Serialize mpv startup and stop across terminals without holding a
        # SQLite write transaction while waiting for a process or socket.
        with self.store.path.with_suffix(".playback.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def start_session(
        self, paths: list[Path], track_id: int | None, save_session: Callable[[], int | None]
    ) -> tuple[int | None, subprocess.Popen[bytes]]:
        """Reserve playback before publishing a new CLI session or replay."""

        with self._handoff():
            pid = self.current_pid()
            if pid is not None:
                if pid_running(pid):
                    raise PlaybackControlError("Tonepath is already playing. Run 'tonepath stop' first.")
                self._clear_recorded()
            session_id = save_session()
            return session_id, self._start(paths, session_id, track_id)

    def start(
        self,
        paths: list[Path],
        session_id: int | None = None,
        track_id: int | None = None,
    ) -> subprocess.Popen[bytes]:
        """Start only if another terminal hasn't taken over since planning."""

        with self._handoff():
            if self.current_pid() is not None:
                raise PlaybackControlError("Tonepath is already playing. Run 'tonepath stop' first.")
            return self._start(paths, session_id, track_id)

    def _start(
        self, paths: list[Path], session_id: int | None, track_id: int | None
    ) -> subprocess.Popen[bytes]:
        ipc_path = new_ipc_path()
        process = self.adapter.start(paths, ipc_path=ipc_path, volume=self.volume)
        try:
            self.adapter.wait_for_ipc(ipc_path, process)
            self.store.start_play(session_id, track_id, player=(process.pid, ipc_path))
        except (RuntimeError, sqlite3.Error, OSError, ValueError, KeyboardInterrupt) as exc:
            self.adapter.stop_process(process)
            remove_managed_ipc_socket(ipc_path)
            if isinstance(exc, (sqlite3.Error, OSError, ValueError)):
                raise PlaybackControlError(f"Could not record playback: {exc}") from exc
            raise
        self.process = process
        self.ipc_path = ipc_path
        return process

    def state(self) -> PlaybackState:
        """Return live playback properties from mpv."""

        ipc_path = self.active_ipc_path()
        if ipc_path is None or (self.process is not None and self.process.poll() is not None):
            return PlaybackState(False, False, None, None, None)
        paused = bool(self.adapter.send_command(ipc_path, ["get_property", "pause"]))
        position = optional_float(read_optional_property(self.adapter, ipc_path, "time-pos"))
        duration = optional_float(read_optional_property(self.adapter, ipc_path, "duration"))
        volume = optional_float(read_optional_property(self.adapter, ipc_path, "volume"))
        if volume is not None:
            self.volume = volume
        return PlaybackState(True, paused, position, duration, volume)

    def pause(self) -> None:
        """Pause the active mpv process without ending its play record."""

        self.adapter.send_command(self.require_ipc_path(), ["set_property", "pause", True])

    def resume(self) -> None:
        """Resume the active mpv process without creating another play record."""

        self.adapter.send_command(self.require_ipc_path(), ["set_property", "pause", False])

    def seek_relative(self, seconds: float) -> None:
        """Seek relative to the current position without changing queue state."""

        self.adapter.send_command(self.require_ipc_path(), ["seek", seconds, "relative+exact"])

    def adjust_volume(self, delta: float) -> float:
        """Adjust managed mpv volume and return the clamped value."""

        self.volume = min(max(self.volume + delta, 0.0), 100.0)
        self.adapter.send_command(self.require_ipc_path(), ["set_property", "volume", self.volume])
        return self.volume

    def active_ipc_path(self) -> Path | None:
        """Return the active process IPC path, including recorded state."""

        if self.ipc_path is not None:
            return self.ipc_path
        value = self.store.get_app_state(CURRENT_MPV_IPC_PATH_KEY)
        return Path(value) if value else None

    def require_ipc_path(self) -> Path:
        """Return the active IPC path or fail with a user-facing error."""

        ipc_path = self.active_ipc_path()
        if ipc_path is None:
            raise RuntimeError("No controllable Tonepath playback is active.")
        return ipc_path

    def replace(
        self,
        paths: list[Path],
        session_id: int | None = None,
        track_id: int | None = None,
        mark_current_skipped: bool = False,
    ) -> subprocess.Popen[bytes]:
        """Stop current playback and start replacement playback."""

        with self._handoff():
            if self.process is not None:
                self.adapter.stop_process(self.process)
                if not self._clear(mark_current_skipped):
                    raise PlaybackControlError("Playback changed in another terminal. Press Space to play.")
            else:
                self._stop_recorded(mark_current_skipped)
            return self._start(paths, session_id, track_id)

    def wait_foreground(self, process: subprocess.Popen[bytes]) -> int:
        """Wait for foreground playback and clear PID state when it ends."""

        try:
            return self.adapter.wait_and_stop_on_interrupt(process)
        finally:
            if self.process is process:
                self.clear()

    def stop_current(self, mark_skipped: bool = False, *, include_recorded: bool = False) -> bool:
        """Only explicit stop or replacement should reach another player's PID."""

        if self.process is None:
            return include_recorded and self.stop_recorded(mark_skipped=mark_skipped) is not None
        self.adapter.stop_process(self.process)
        return self.clear(mark_skipped=mark_skipped)

    def stop_recorded(self, mark_skipped: bool = False) -> int | None:
        """Return the PID stopped during this handoff, not a prior observation."""

        if self.process is not None:
            pid = self.process.pid
            return pid if self.stop_current(mark_skipped) else None
        with self._handoff():
            return self._stop_recorded(mark_skipped)

    def _stop_recorded(self, mark_skipped: bool) -> int | None:
        pid = self.current_pid()
        stopped = pid is not None and self.adapter.stop_pid(pid)
        self._clear_recorded(mark_skipped)
        return pid if stopped else None

    def _clear_recorded(self, mark_skipped: bool = False) -> None:
        # Only explicit remote control or stale PID recovery may release a
        # player we didn't start. The caller holds the handoff lock.
        ipc_path = self.active_ipc_path()
        self.store.clear_playback(None, skipped=mark_skipped)
        remove_managed_ipc_socket(ipc_path)

    def poll_exit(self) -> int | str | None:
        """Only the current owner's natural exit permits auto-advance."""

        if self.process is None:
            return None
        code = self.process.poll()
        if code is not None and not self.clear():
            return EXTERNAL_STOP
        return code

    def current_pid(self) -> int | None:
        """Return the recorded Tonepath mpv PID if it is valid."""

        value = self.store.get_app_state(CURRENT_MPV_PID_KEY)
        return parse_int(value)

    def current_play_id(self) -> int | None:
        """Return the recorded Tonepath play row id if it is valid."""

        value = self.store.get_app_state(CURRENT_PLAY_ID_KEY)
        return parse_int(value)

    def live_track_id(self) -> int:
        """Identify the playing or paused file, including advances within an mpv playlist."""

        ipc = self.active_ipc_path()
        if ipc is None:
            raise PlaybackControlError("No active track. Start playback in Tonepath first.")
        try:
            path = self.adapter.send_command(ipc, ["get_property", "path"])
        except RuntimeError as exc:
            raise PlaybackControlError("No active track could be confirmed with mpv.") from exc
        if not isinstance(path, str) or not path or self.active_ipc_path() != ipc:
            raise PlaybackControlError("No active track could be confirmed. Try again.")
        track_id = self.store.track_id_for_path(path)
        if track_id is None:
            raise PlaybackControlError("Current track is not in the library.")
        return track_id

    def clear(self, mark_skipped: bool = False) -> bool:
        """Release local resources even if another terminal replaced this player."""

        with self._handoff():
            return self._clear(mark_skipped)

    def _clear(self, mark_skipped: bool = False) -> bool:
        if self.process is None or self.ipc_path is None:
            return False
        ipc_path = self.ipc_path
        released = self.store.clear_playback((self.process.pid, ipc_path), skipped=mark_skipped)
        self.process = None
        self.ipc_path = None
        remove_managed_ipc_socket(ipc_path)
        return released


def parse_int(value: str | None) -> int | None:
    """Parse an optional integer state value."""

    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def optional_float(value: object) -> float | None:
    """Convert one mpv property to a float when available."""

    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise RuntimeError(f"mpv returned a non-numeric playback property: {value!r}") from None


def read_optional_property(adapter: MpvAdapter, ipc_path: Path, name: str) -> object:
    """Read an mpv property that may be unavailable while media is loading."""

    try:
        return adapter.send_command(ipc_path, ["get_property", name])
    except MpvCommandError as exc:
        if exc.error == "property unavailable":
            return None
        raise


def new_ipc_path() -> Path:
    """Return a unique workspace-local mpv IPC socket path."""

    run_dir = config.ensure_data_dir() / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir / f"mpv-{uuid4().hex}.sock"


def remove_managed_ipc_socket(path: Path | None) -> None:
    """Remove one Tonepath-generated mpv socket without touching other paths."""

    if path is None or path.parent != config.data_dir() / "run":
        return
    name = path.name
    if not name.startswith("mpv-") or not name.endswith(".sock"):
        return
    token = name[len("mpv-") : -len(".sock")]
    if len(token) != 32 or any(character not in "0123456789abcdef" for character in token):
        return
    path.unlink(missing_ok=True)
