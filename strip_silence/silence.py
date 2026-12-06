"""Build keep-intervals from word timings with padding."""

from __future__ import annotations

from dataclasses import dataclass, field

from strip_silence.config import (
    DEFAULT_PAD_AFTER,
    DEFAULT_PAD_BEFORE,
    DEFAULT_TRIGGER_PHRASE,
    FINAL_WORD_BUFFER_SECONDS,
    SPEECH_GAP_THRESHOLD,
)
from strip_silence.repeats import drop_repeated_takes, group_speech_utterances
from strip_silence.transcribe import WordTiming


@dataclass(frozen=True)
class TimeRange:
    start: float
    end: float

    def clamped(self, duration: float) -> TimeRange | None:
        start = max(0.0, self.start)
        end = min(duration, self.end) if duration > 0 else max(0.0, self.end)
        if end <= start:
            return None
        return TimeRange(start=start, end=end)


@dataclass(frozen=True)
class KeepIntervalsResult:
    intervals: list[TimeRange]
    dropped_utterances: int = 0
    dropped_ranges: list[tuple[float, float]] = field(default_factory=list)


def group_speech_blocks(
    words: list[WordTiming],
    gap_threshold: float = SPEECH_GAP_THRESHOLD,
) -> list[TimeRange]:
    """Merge consecutive words into speech blocks when gaps are small."""
    return [
        TimeRange(start=u.start, end=u.end)
        for u in group_speech_utterances(words, gap_threshold=gap_threshold)
    ]


def merge_ranges(ranges: list[TimeRange]) -> list[TimeRange]:
    """Merge overlapping or touching time ranges."""
    if not ranges:
        return []

    ordered = sorted(ranges, key=lambda r: (r.start, r.end))
    merged: list[TimeRange] = [ordered[0]]

    for current in ordered[1:]:
        last = merged[-1]
        if current.start <= last.end:
            merged[-1] = TimeRange(start=last.start, end=max(last.end, current.end))
        else:
            merged.append(current)

    return merged


def subtract_ranges(
    ranges: list[TimeRange],
    excluded_ranges: list[TimeRange],
) -> list[TimeRange]:
    """Remove excluded time spans from keep ranges."""
    if not ranges or not excluded_ranges:
        return list(ranges)

    exclusions = merge_ranges(excluded_ranges)
    remaining: list[TimeRange] = []
    for original in ranges:
        fragments = [original]
        for excluded in exclusions:
            next_fragments: list[TimeRange] = []
            for fragment in fragments:
                if excluded.end <= fragment.start or excluded.start >= fragment.end:
                    next_fragments.append(fragment)
                    continue
                if fragment.start < excluded.start:
                    next_fragments.append(
                        TimeRange(start=fragment.start, end=excluded.start)
                    )
                if excluded.end < fragment.end:
                    next_fragments.append(
                        TimeRange(start=excluded.end, end=fragment.end)
                    )
            fragments = next_fragments
            if not fragments:
                break
        remaining.extend(fragment for fragment in fragments if fragment.end > fragment.start)
    return remaining


def build_keep_intervals(
    words: list[WordTiming],
    duration: float,
    pad_before: float = DEFAULT_PAD_BEFORE,
    pad_after: float = DEFAULT_PAD_AFTER,
    gap_threshold: float = SPEECH_GAP_THRESHOLD,
    remove_repeats: bool = False,
    trigger_phrase: str = DEFAULT_TRIGGER_PHRASE,
    excluded_ranges: list[TimeRange] | None = None,
) -> KeepIntervalsResult:
    """
    Expand speech blocks by padding, clamp to media duration, merge overlaps.

    pad_after: seconds kept after speech ends
    pad_before: seconds kept before speech begins again
    remove_repeats: drop partial sentences ending with the trigger phrase
    trigger_phrase: phrase that marks the previous take for removal
    """
    if duration < 0:
        raise ValueError("duration must be non-negative")
    if pad_before < 0 or pad_after < 0:
        raise ValueError("padding values must be non-negative")

    dropped_utterances = 0
    dropped_ranges: list[tuple[float, float]] = []
    working_words = words
    protected_exclusions = list(excluded_ranges or [])

    if remove_repeats:
        drop_result = drop_repeated_takes(
            words,
            trigger_phrase=trigger_phrase,
            gap_threshold=gap_threshold,
        )
        working_words = drop_result.words
        dropped_utterances = drop_result.dropped_utterances
        dropped_ranges = list(drop_result.dropped_ranges)
        protected_exclusions.extend(
            TimeRange(start=start, end=end)
            for start, end in drop_result.dropped_ranges
        )

    blocks = group_speech_blocks(working_words, gap_threshold=gap_threshold)
    padded: list[TimeRange] = []
    for index, block in enumerate(blocks):
        end_padding = pad_after
        if index == len(blocks) - 1:
            end_padding = max(pad_after, FINAL_WORD_BUFFER_SECONDS)
        expanded = TimeRange(
            start=block.start - pad_before,
            end=block.end + end_padding,
        ).clamped(duration)
        if expanded is not None:
            padded.append(expanded)

    return KeepIntervalsResult(
        intervals=merge_ranges(
            subtract_ranges(
                padded,
                [
                    clamped
                    for excluded in protected_exclusions
                    if (clamped := excluded.clamped(duration)) is not None
                ],
            )
        ),
        dropped_utterances=dropped_utterances,
        dropped_ranges=dropped_ranges,
    )
