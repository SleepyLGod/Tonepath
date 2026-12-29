"""Terminal presentation of the listening path, progress and queue changes."""

from __future__ import annotations

from itertools import groupby, zip_longest

from rich.text import Text
from textual.color import Color

from tonepath.display import display_label, display_title, measure_path
from tonepath.models import CandidateScore, SessionPlan
from tonepath.tui_theme import TonepathPalette


def queue_changes(
    before: list[CandidateScore], after: list[CandidateScore], start: int,
) -> dict[int, tuple[str, str]]:
    """Describe changed track positions, not rescored picks or a moving playhead."""

    changes = {}
    for number, (old, new) in enumerate(zip_longest(before, after), start=start):
        left = old.track if old else None
        right = new.track if new else None
        if left and right and left.same_recording(right):
            continue
        previous = display_title(left) if left else "Empty"
        current = display_title(right) if right else "Removed"
        if left and right and previous == current:
            previous, current = display_label(left), display_label(right)
            if previous == current and left.id == right.id:
                current += " (new recording)"
            elif previous == current:
                previous, current = f"{previous} #{left.id}", f"{current} #{right.id}"
        changes[number] = (" ".join(previous.split()), " ".join(current.split()))
    return changes


def format_clock(seconds: float) -> str:
    """Return a compact m:ss clock label."""

    minutes, remainder = divmod(max(int(seconds), 0), 60)
    return f"{minutes}:{remainder:02d}"


def spaced(left: Text, right: Text, width: int) -> Text:
    """Align a pair of labels without wrapping a long title onto the next row."""

    left.truncate(max(0, width - right.cell_len - 1), overflow="ellipsis")
    return Text.assemble(left, " " * max(0, width - left.cell_len - right.cell_len), right)


def gradient(value: str, start: str, end: str) -> Text:
    """Color single-cell meter glyphs in a bounded number of terminal spans."""

    text = Text(value)
    first, last = Color.parse(start), Color.parse(end)
    steps = min(len(value), 8)
    for i in range(steps):
        color = first.blend(last, i / max(1, steps - 1))
        text.stylize(color.hex, i * len(value) // steps, (i + 1) * len(value) // steps)
    return text


def rail(width: int, fraction: float | None, marker: str, start: str, end: str, muted: str) -> Text:
    """Draw a live position or an unfilled rail when the position is unknown."""

    if fraction is None:
        return Text("─" * width, style=muted)
    pos = round(min(1.0, max(0.0, fraction)) * (width - 1))
    return Text.assemble(gradient("━" * pos + marker, start, end), ("─" * (width - pos - 1), muted))


def phase_color(index: int, palette: TonepathPalette) -> str:
    """Keep each successive phase the same color on the rail and in Up Next."""

    colors = (palette.primary, palette.secondary, palette.success)
    return colors[min(index, len(colors) - 1)]


def render_path(
    plan: SessionPlan,
    queue: list[CandidateScore],
    index: int,
    position: float | None,
    width: int,
    palette: TonepathPalette,
    *,
    finished: bool = False,
) -> Text:
    """Show the position in the actual queue, not time spent listening or a mood estimate."""

    request = plan.request
    heading = Text("PATH  ", style=f"bold {palette.text}")
    heading.append(f"{request.source_state} → {request.target_state}", style=palette.muted)
    if not queue or (not finished and index >= len(queue)):
        return heading
    # A final Skip leaves the cursor past the queue, not a completed last track.
    skipped_last = finished and index >= len(queue)
    if skipped_last:
        index, position = len(queue) - 1, None
    elif finished:
        index = len(queue)

    # Group adjacent picks, so missing tracks in replay never create phantom phases.
    groups = [(label, list(items)) for label, items in groupby(queue, lambda item: item.phase.label)]
    timing = measure_path(plan, queue)
    total = timing.queue_sec
    # The final phase start already appears on the rail.
    caption = timing.describe(plan.phases[-1].label, show_arrival=False)
    summary = spaced(heading, Text(caption, style=palette.muted), width)
    labels, bars = Text(), Text()
    usable = width - 2 * (len(groups) - 1)
    # Reserve readable labels even for a very short final phase.
    minimum = min(20 if total else 13, usable // len(groups))
    if minimum < 4:
        return summary
    start, first, used = 0.0, 0, 0
    for i, (label, items) in enumerate(groups):
        weights = [item.track.duration or 0 for item in items] if total else [1] * len(items)
        duration = sum(weights)
        end = start + duration
        last = first + len(items)
        ideal = round(usable * end / (total or len(queue))) - used
        size = min(max(minimum, ideal), usable - used - minimum * (len(groups) - i - 1))
        used += size
        active = first <= index < last
        color = phase_color(i, palette)
        following = phase_color(i + 1, palette)
        playing = active and not finished
        symbol = "▶" if playing else "✓" if last <= index else "○"
        name = Text(f"{symbol} {label.capitalize()}", style=f"bold {color}" if playing else palette.muted)
        if total:
            name.append(f"  {format_clock(round(start))}", style=palette.muted)
        name.truncate(size, overflow="ellipsis", pad=True)
        if i:
            labels.append("  ")
            bars.append("  ")
        labels.append(name)
        if active:
            offset = index - first
            within = min(position or 0, weights[offset]) if total else 0
            fraction = (sum(weights[:offset]) + within) / duration
            bars.append(rail(size, fraction, "○" if skipped_last else "◆", color, following, palette.muted))
        elif last <= index:
            bars.append(gradient("━" * size, color, following))
        else:
            bars.append("─" * size, style=palette.muted)
        first, start = last, end
    return Text.assemble(summary, "\n", labels, "\n", bars, no_wrap=True, overflow="ellipsis")
