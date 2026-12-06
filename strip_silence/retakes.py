"""Optional OpenAI-assisted retake detection."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from strip_silence.config import (
    OPENAI_LINES_PER_REQUEST,
    OPENAI_MAX_RETRIES,
    OPENAI_MAX_REMOVAL_RATIO,
    OPENAI_MODEL,
    OPENAI_TIMEOUT_SECONDS,
    INLINE_REPEAT_MAX_GAP_SECONDS,
    REPEAT_COMPARE_WORD_WINDOW,
    REPEAT_MAX_GAP_SECONDS,
    REPEAT_MIN_PREFIX_WORDS,
    SPEECH_GAP_THRESHOLD,
)
from strip_silence.repeats import (
    WordIndexRange,
    group_speech_utterances,
    merge_word_ranges,
    normalize_token,
)
from strip_silence.transcribe import WordTiming


class AIRetakeError(RuntimeError):
    """Raised when AI retake detection cannot produce valid ranges."""


@dataclass(frozen=True)
class ScriptLine:
    """A selectable, original span of transcript words."""

    line_index: int
    start_word_index: int
    end_word_index: int
    text: str
    start: float
    end: float


def _is_sentence_boundary(text: str) -> bool:
    return bool(
        re.search(
            r"""[.!?](?:["'”’)\]]*)$|(?:--|—|–)\s*$""",
            text.strip(),
        )
    )


def _is_punctuation_only(text: str) -> bool:
    return bool(re.fullmatch(r"[.!?]+", text.strip()))


def build_script_lines(
    words: list[WordTiming],
    gap_threshold: float = SPEECH_GAP_THRESHOLD,
) -> list[ScriptLine]:
    """Group timed words into original sentence/speech lines for AI review."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    if not ordered:
        return []

    boundaries = [0]
    for index in range(1, len(ordered)):
        previous = ordered[index - 1]
        current = ordered[index]
        if (
            current.start - previous.end > gap_threshold
            or (
                _is_sentence_boundary(previous.text)
                and not (
                    _is_punctuation_only(previous.text)
                    and _is_punctuation_only(current.text)
                )
            )
        ):
            boundaries.append(index)
    boundaries.append(len(ordered))

    lines: list[ScriptLine] = []
    for line_index, (start_index, end_index) in enumerate(
        zip(boundaries, boundaries[1:])
    ):
        line_words = ordered[start_index:end_index]
        lines.append(
            ScriptLine(
                line_index=line_index,
                start_word_index=start_index,
                end_word_index=end_index - 1,
                text=" ".join(word.text for word in line_words),
                start=line_words[0].start,
                end=line_words[-1].end,
            )
        )
    return lines


def find_truncated_ranges(words: list[WordTiming]) -> list[WordIndexRange]:
    """Find obvious incomplete retake lines marked with a cutoff."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    lines = build_script_lines(ordered)
    ranges: list[WordIndexRange] = []
    for line_index, line in enumerate(lines):
        cutoff_index = _last_cutoff_word_index(ordered, line)
        if cutoff_index is not None:
            start_line_index = line_index
            while start_line_index > 0:
                previous = lines[start_line_index - 1]
                current = lines[start_line_index]
                if (
                    _is_sentence_boundary(previous.text)
                    or (
                        current.start - previous.end
                        > INLINE_REPEAT_MAX_GAP_SECONDS
                    )
                ):
                    break
                start_line_index -= 1
            ranges.append(
                WordIndexRange(
                    start_index=lines[start_line_index].start_word_index,
                    end_index=cutoff_index,
                )
            )
    return merge_word_ranges(
        ranges
    )


def _is_cutoff_line(text: str) -> bool:
    return bool(
        re.search(
            r"""(?:\.\s*){3}$|…\s*$|(?:--|—|–)\s*$""",
            text.strip(),
        )
    )


def _is_cutoff_word(text: str) -> bool:
    return bool(
        re.search(
            r"""(?:\.\s*){3}$|…\s*$|(?:--|—|–)\s*$""",
            text.strip(),
        )
    )


def _last_cutoff_word_index(
    words: list[WordTiming],
    line: ScriptLine,
) -> int | None:
    cutoff_indexes = [
        index
        for index in range(line.start_word_index, line.end_word_index + 1)
        if _is_cutoff_word(words[index].text)
    ]
    return cutoff_indexes[-1] if cutoff_indexes else None


def _line_has_cutoff(words: list[WordTiming], line: ScriptLine) -> bool:
    return _last_cutoff_word_index(words, line) is not None


def find_duplicate_ranges(words: list[WordTiming]) -> list[WordIndexRange]:
    """Find adjacent identical lines and remove the earlier occurrence."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    lines = build_script_lines(ordered)
    ranges: list[WordIndexRange] = []
    for previous, current in zip(lines, lines[1:]):
        if _is_cutoff_line(previous.text):
            continue
        previous_tokens = _line_tokens(ordered, previous)
        current_tokens = _line_tokens(ordered, current)
        if previous_tokens and previous_tokens == current_tokens:
            ranges.append(
                WordIndexRange(
                    start_index=current.start_word_index,
                    end_index=current.end_word_index,
                )
            )
    return ranges


def validate_ai_word_ranges(
    ranges: list[WordIndexRange],
    lines: list[ScriptLine],
    word_count: int,
    *,
    max_removal_ratio: float | None = OPENAI_MAX_REMOVAL_RATIO,
) -> list[WordIndexRange]:
    """
    Allow only complete lines or prefixes at the start of a line.

    This prevents a bad AI response from deleting arbitrary middle sections or
    ranges that cross a boundary between unrelated sentences.
    """
    validated: list[WordIndexRange] = []
    for word_range in ranges:
        matching_line = next(
            (
                line
                for line in lines
                if line.start_word_index <= word_range.start_index
                and word_range.end_index <= line.end_word_index
            ),
            None,
        )
        if matching_line is None or (
            word_range.start_index != matching_line.start_word_index
        ):
            raise AIRetakeError(
                "AI may remove only a complete line or a line prefix."
            )
        validated.append(word_range)

    merged = merge_word_ranges(validated)
    if max_removal_ratio is not None and word_count:
        removed_words = sum(
            word_range.end_index - word_range.start_index + 1
            for word_range in merged
        )
        if removed_words / word_count > max_removal_ratio:
            raise AIRetakeError(
                "AI proposed removing too much of the transcript."
            )
    return merged


def _line_tokens(
    words: list[WordTiming],
    line: ScriptLine,
) -> tuple[str, ...]:
    return tuple(
        token
        for index in range(line.start_word_index, line.end_word_index + 1)
        if (token := normalize_token(words[index].text))
    )


def _find_repeated_suffix_specs(
    words: list[WordTiming],
) -> list[tuple[WordIndexRange, bool]]:
    """Return repeated-line ranges and whether each is safe automatically."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    lines = build_script_lines(ordered)
    specs: list[tuple[WordIndexRange, bool]] = []
    for previous, current in zip(lines, lines[1:]):
        if _is_cutoff_line(previous.text):
            continue
        previous_tokens = _line_tokens(ordered, previous)
        current_tokens = _line_tokens(ordered, current)
        if len(previous_tokens) < REPEAT_MIN_PREFIX_WORDS:
            continue

        if (
            len(current_tokens) > len(previous_tokens)
            and current_tokens[: len(previous_tokens)] == previous_tokens
        ):
            specs.append(
                (
                    WordIndexRange(
                        start_index=previous.start_word_index,
                        end_index=previous.end_word_index,
                    ),
                    False,
                )
            )
            continue

        max_overlap = min(len(previous_tokens), len(current_tokens))
        for overlap in range(
            max_overlap,
            REPEAT_MIN_PREFIX_WORDS - 1,
            -1,
        ):
            if previous_tokens[-overlap:] != current_tokens[:overlap]:
                continue

            current_word_indexes = [
                index
                for index in range(
                    current.start_word_index,
                    current.end_word_index + 1,
                )
                if normalize_token(ordered[index].text)
            ]
            specs.append(
                (
                    WordIndexRange(
                        start_index=current_word_indexes[0],
                        end_index=current_word_indexes[overlap - 1],
                    ),
                    overlap == len(current_tokens),
                )
            )
            break
    return specs


def find_repeated_suffix_ranges(words: list[WordTiming]) -> list[WordIndexRange]:
    """Return ranges from repeated-line relationships."""
    return merge_word_ranges(
        [word_range for word_range, _ in _find_repeated_suffix_specs(words)]
    )


def find_divergent_prefix_specs(
    words: list[WordTiming],
) -> list[tuple[WordIndexRange, bool]]:
    """Find nearby complete takes with the same opening and different endings."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    lines = build_script_lines(ordered)
    specs: list[tuple[WordIndexRange, bool]] = []
    for previous, current in zip(lines, lines[1:]):
        if _line_has_cutoff(ordered, previous):
            continue
        if not previous.text[:1].isupper():
            continue
        if current.start - previous.end > INLINE_REPEAT_MAX_GAP_SECONDS:
            continue
        previous_tokens = _line_tokens(ordered, previous)
        current_tokens = _line_tokens(ordered, current)
        shared = 0
        for left, right in zip(previous_tokens, current_tokens):
            if left != right:
                break
            shared += 1
        if (
            shared >= REPEAT_MIN_PREFIX_WORDS
            and len(previous_tokens) > shared
            and len(current_tokens) > shared
        ):
            specs.append(
                (
                    WordIndexRange(
                        start_index=previous.start_word_index,
                        end_index=previous.end_word_index,
                    ),
                    False,
                )
            )
    return specs


def find_repeated_take_specs(
    words: list[WordTiming],
) -> list[tuple[WordIndexRange, bool]]:
    """Find repeated take openings across several timed script lines."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    lines = build_script_lines(ordered)
    specs: list[tuple[WordIndexRange, bool]] = []
    for earlier_index, earlier_line in enumerate(lines):
        if not earlier_line.text[:1].isupper():
            continue
        for later_index in range(
            earlier_index + 1,
            min(len(lines), earlier_index + 10),
        ):
            later_line = lines[later_index]
            if later_line.start - earlier_line.start > REPEAT_MAX_GAP_SECONDS:
                break

            all_earlier_positions = [
                word_index
                for line in lines[earlier_index:later_index]
                for word_index in range(
                    line.start_word_index,
                    line.end_word_index + 1,
                )
                if normalize_token(ordered[word_index].text)
            ]
            all_later_positions = [
                word_index
                for line in lines[later_index:]
                for word_index in range(
                    line.start_word_index,
                    line.end_word_index + 1,
                )
                if normalize_token(ordered[word_index].text)
            ]
            earlier_positions = all_earlier_positions[
                :REPEAT_COMPARE_WORD_WINDOW
            ]
            later_positions = all_later_positions[:REPEAT_COMPARE_WORD_WINDOW]
            earlier_tokens = [
                normalize_token(ordered[index].text)
                for index in earlier_positions
            ]
            later_tokens = [
                normalize_token(ordered[index].text)
                for index in later_positions
            ]
            shared = 0
            for left, right in zip(earlier_tokens, later_tokens):
                if left != right:
                    break
                shared += 1
            if (
                shared < REPEAT_MIN_PREFIX_WORDS
                or (
                    len(all_earlier_positions) <= shared
                    and len(all_later_positions) <= shared
                )
            ):
                continue

            cutoff_end: int | None = None
            has_cutoff = False
            for line in lines[earlier_index:later_index]:
                line_cutoff = _last_cutoff_word_index(ordered, line)
                if line_cutoff is not None:
                    cutoff_end = line_cutoff
                    has_cutoff = True
            if cutoff_end is None:
                cutoff_end = lines[later_index - 1].end_word_index
            auto_apply = has_cutoff or (
                len(all_earlier_positions) == shared
                and len(all_later_positions) > shared
                and (
                    later_line.start - lines[later_index - 1].end
                    > SPEECH_GAP_THRESHOLD
                )
            )
            specs.append(
                (
                    WordIndexRange(
                        start_index=earlier_line.start_word_index,
                        end_index=cutoff_end,
                    ),
                    auto_apply,
                )
            )
            break
    return specs


def find_timing_boundary_prefix_ranges(
    words: list[WordTiming],
) -> list[WordIndexRange]:
    """Find repeated prefixes across short speech-block boundaries."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    utterances = group_speech_utterances(
        ordered,
        gap_threshold=SPEECH_GAP_THRESHOLD,
    )
    word_indexes = {id(word): index for index, word in enumerate(ordered)}
    ranges: list[WordIndexRange] = []
    for previous, current in zip(utterances, utterances[1:]):
        gap = current.start - previous.end
        if not (
            SPEECH_GAP_THRESHOLD
            < gap
            <= INLINE_REPEAT_MAX_GAP_SECONDS
        ):
            continue
        previous_tokens = [
            normalize_token(word.text)
            for word in previous.words
            if normalize_token(word.text)
        ]
        current_tokens = [
            normalize_token(word.text)
            for word in current.words
            if normalize_token(word.text)
        ]
        if (
            len(previous_tokens) >= REPEAT_MIN_PREFIX_WORDS
            and len(current_tokens) > len(previous_tokens)
            and current_tokens[: len(previous_tokens)] == previous_tokens
        ):
            ranges.append(
                WordIndexRange(
                    start_index=word_indexes[id(previous.words[0])],
                    end_index=word_indexes[id(previous.words[-1])],
                )
            )
    return merge_word_ranges(ranges)


def find_prefixes_across_cutoff_lines(
    words: list[WordTiming],
) -> list[WordIndexRange]:
    """Find an earlier prefix separated from its restart by cutoff lines."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    lines = build_script_lines(ordered)
    ranges: list[WordIndexRange] = []
    for earlier_index, earlier_line in enumerate(lines):
        earlier_positions = [
            index
            for index in range(
                earlier_line.start_word_index,
                earlier_line.end_word_index + 1,
            )
            if normalize_token(ordered[index].text)
        ]
        earlier_tokens = [
            normalize_token(ordered[index].text)
            for index in earlier_positions
        ]
        if len(earlier_tokens) < REPEAT_MIN_PREFIX_WORDS:
            continue

        for later_index in range(
            earlier_index + 2,
            min(len(lines), earlier_index + 4),
        ):
            if not all(
                _line_has_cutoff(ordered, lines[index])
                for index in range(earlier_index + 1, later_index)
            ):
                continue

            later_line = lines[later_index]
            later_positions = [
                index
                for index in range(
                    later_line.start_word_index,
                    later_line.end_word_index + 1,
                )
                if normalize_token(ordered[index].text)
            ]
            later_tokens = [
                normalize_token(ordered[index].text)
                for index in later_positions
            ]
            max_phrase = min(
                REPEAT_COMPARE_WORD_WINDOW,
                len(earlier_tokens),
                len(later_tokens) - 1,
            )
            line_found = False
            for phrase_length in range(
                max_phrase,
                REPEAT_MIN_PREFIX_WORDS - 1,
                -1,
            ):
                if (
                    earlier_tokens[:phrase_length]
                    != later_tokens[:phrase_length]
                ):
                    continue
                cutoff_end = _last_cutoff_word_index(
                    ordered,
                    lines[later_index - 1],
                )
                ranges.append(
                    WordIndexRange(
                        start_index=earlier_line.start_word_index,
                        end_index=(
                            lines[later_index - 1].end_word_index
                            if cutoff_end is None
                            else cutoff_end
                        ),
                    )
                )
                line_found = True
                break
            if line_found:
                break
    return merge_word_ranges(ranges)


def find_inline_prefix_ranges(words: list[WordTiming]) -> list[WordIndexRange]:
    """Find an earlier repeated prefix inside one sentence-like line."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    ranges = (
        find_timing_boundary_prefix_ranges(ordered)
        + find_prefixes_across_cutoff_lines(ordered)
    )
    for line in build_script_lines(ordered):
        if _is_cutoff_line(line.text):
            continue
        token_positions = [
            (
                index,
                normalize_token(ordered[index].text),
            )
            for index in range(
                line.start_word_index,
                line.end_word_index + 1,
            )
            if normalize_token(ordered[index].text)
        ]
        tokens = [token for _, token in token_positions]
        max_phrase = min(REPEAT_COMPARE_WORD_WINDOW, len(tokens) // 2)
        line_found = False
        for phrase_length in range(
            max_phrase,
            REPEAT_MIN_PREFIX_WORDS - 1,
            -1,
        ):
            opening = tokens[:phrase_length]
            for repeat_start in range(
                phrase_length,
                len(tokens) - phrase_length + 1,
            ):
                if tokens[repeat_start : repeat_start + phrase_length] != opening:
                    continue
                ranges.append(
                    WordIndexRange(
                        start_index=line.start_word_index,
                        end_index=token_positions[repeat_start - 1][0],
                    )
                )
                line_found = True
                break
            if line_found:
                break
    return merge_word_ranges(ranges)


@dataclass(frozen=True)
class RetakeCandidate:
    candidate_id: str
    word_range: WordIndexRange
    kind: str
    text: str
    auto_apply: bool = False


def _protected_fact_key(text: str) -> str | None:
    if not re.search(
        r"""(?:https?://|www\.|[$€£]\s*\d|\d)""",
        text,
        re.IGNORECASE,
    ):
        return None
    return normalize_token(text)


def _range_preserves_unique_facts(
    words: list[WordTiming],
    word_range: WordIndexRange,
) -> bool:
    fact_counts: dict[str, int] = {}
    fact_indexes: dict[str, list[int]] = {}
    for index, word in enumerate(words):
        key = _protected_fact_key(word.text)
        if key:
            fact_counts[key] = fact_counts.get(key, 0) + 1
            fact_indexes.setdefault(key, []).append(index)

    for key, indexes in fact_indexes.items():
        if (
            fact_counts[key] == 1
            and word_range.start_index <= indexes[0] <= word_range.end_index
        ):
            return False
    return True


def build_retake_candidates(words: list[WordTiming]) -> list[RetakeCandidate]:
    """Build bounded, evidence-backed ranges for AI to choose from."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    specs: dict[WordIndexRange, tuple[str, bool]] = {}
    for word_range in find_truncated_ranges(ordered):
        specs[word_range] = ("cutoff", True)
    for word_range in find_duplicate_ranges(ordered):
        specs[word_range] = ("duplicate_line", True)
    for word_range, auto_apply in _find_repeated_suffix_specs(ordered):
        specs[word_range] = ("repeated_suffix", auto_apply)
    for word_range, auto_apply in find_divergent_prefix_specs(ordered):
        specs[word_range] = ("alternate_take", auto_apply)
    for word_range, auto_apply in find_repeated_take_specs(ordered):
        if word_range not in specs or auto_apply:
            specs[word_range] = ("alternate_take", auto_apply)
        if auto_apply:
            for existing_range, (kind, _) in list(specs.items()):
                if (
                    kind == "repeated_suffix"
                    and existing_range.start_index == word_range.end_index + 1
                ):
                    del specs[existing_range]
    for word_range in find_inline_prefix_ranges(ordered):
        specs[word_range] = ("inline_prefix", True)

    candidates: list[RetakeCandidate] = []
    for index, (word_range, (kind, auto_apply)) in enumerate(specs.items(), 1):
        if not _range_preserves_unique_facts(ordered, word_range):
            continue
        candidates.append(
            RetakeCandidate(
                candidate_id=f"retake_{index:03d}",
                word_range=word_range,
                kind=kind,
                text=" ".join(
                    word.text
                    for word in ordered[
                        word_range.start_index : word_range.end_index + 1
                    ]
                ),
                auto_apply=auto_apply,
            )
        )
    return candidates


def find_obvious_retake_ranges(words: list[WordTiming]) -> list[WordIndexRange]:
    """Return only high-confidence deterministic retake ranges."""
    return merge_word_ranges(
        [
            candidate.word_range
            for candidate in build_retake_candidates(words)
            if candidate.auto_apply
        ]
    )


def parse_ai_word_ranges(
    payload: object,
    word_count: int,
    *,
    allowed_start_index: int | None = None,
    allowed_end_index: int | None = None,
) -> list[WordIndexRange]:
    """Validate the model's original word-index removal ranges."""
    if not isinstance(payload, dict):
        raise AIRetakeError("AI response must be a JSON object.")

    raw_ranges = payload.get("remove_word_ranges")
    if not isinstance(raw_ranges, list):
        raise AIRetakeError("AI response is missing remove_word_ranges.")

    ranges: list[WordIndexRange] = []
    for item in raw_ranges:
        if not isinstance(item, dict):
            raise AIRetakeError("AI returned an invalid word range.")
        start_index = item.get("start_word_index")
        end_index = item.get("end_word_index")
        if (
            isinstance(start_index, bool)
            or isinstance(end_index, bool)
            or not isinstance(start_index, int)
            or not isinstance(end_index, int)
        ):
            raise AIRetakeError("AI word range indexes must be integers.")
        if (
            start_index < 0
            or end_index < start_index
            or end_index >= word_count
            or (
                allowed_start_index is not None
                and start_index < allowed_start_index
            )
            or (
                allowed_end_index is not None
                and end_index > allowed_end_index
            )
        ):
            raise AIRetakeError("AI returned an out-of-bounds word range.")
        ranges.append(
            WordIndexRange(
                start_index=start_index,
                end_index=end_index,
            )
        )
    return merge_word_ranges(ranges)


def _indexed_lines(
    lines: list[ScriptLine],
    words: list[WordTiming],
) -> list[dict[str, Any]]:
    return [
        {
            "line_index": line.line_index,
            "text": line.text,
            "start_word_index": line.start_word_index,
            "end_word_index": line.end_word_index,
            "words": [
                {
                    "word_index": index,
                    "text": words[index].text,
                }
                for index in range(
                    line.start_word_index,
                    line.end_word_index + 1,
                )
            ],
        }
        for line in lines
    ]


def _line_chunks(
    lines: list[ScriptLine],
    max_lines: int = OPENAI_LINES_PER_REQUEST,
) -> list[tuple[list[ScriptLine], int, int]]:
    """Return batches with one neighboring line on each side for context."""
    chunks: list[tuple[list[ScriptLine], int, int]] = []
    for core_start in range(0, len(lines), max_lines):
        core_end = min(len(lines), core_start + max_lines)
        context_start = max(0, core_start - 1)
        context_end = min(len(lines), core_end + 1)
        chunks.append(
            (
                lines[context_start:context_end],
                lines[core_start].start_word_index,
                lines[core_end - 1].end_word_index,
            )
        )
    return chunks


def _response_schema() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "retake_candidate_selection",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "remove_candidate_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["remove_candidate_ids"],
                "additionalProperties": False,
            },
        },
    }


def parse_ai_candidate_ids(
    payload: object,
    candidates: list[RetakeCandidate],
) -> list[RetakeCandidate]:
    """Validate AI's candidate-ID response without accepting new ranges."""
    if not isinstance(payload, dict):
        raise AIRetakeError("AI response must be a JSON object.")
    raw_ids = payload.get("remove_candidate_ids")
    if not isinstance(raw_ids, list):
        raise AIRetakeError("AI response is missing remove_candidate_ids.")
    candidate_map = {candidate.candidate_id: candidate for candidate in candidates}
    selected: list[RetakeCandidate] = []
    for candidate_id in raw_ids:
        if not isinstance(candidate_id, str) or candidate_id not in candidate_map:
            raise AIRetakeError("AI returned an unknown retake candidate.")
        selected.append(candidate_map[candidate_id])
    return selected


def validate_ai_candidates(
    candidates: list[RetakeCandidate],
    words: list[WordTiming],
    *,
    max_removal_ratio: float | None = OPENAI_MAX_REMOVAL_RATIO,
) -> list[WordIndexRange]:
    """Apply final safety checks to AI-selected, precomputed candidates."""
    ranges: list[WordIndexRange] = []
    for candidate in candidates:
        if not _range_preserves_unique_facts(words, candidate.word_range):
            raise AIRetakeError(
                "AI selected a candidate containing a unique protected fact."
            )
        ranges.append(candidate.word_range)

    merged = merge_word_ranges(ranges)
    removed_indexes = {
        index
        for word_range in merged
        for index in range(
            word_range.start_index,
            word_range.end_index + 1,
        )
    }
    if len(removed_indexes) >= len(words) and words:
        raise AIRetakeError("AI selected every transcript word for removal.")
    if max_removal_ratio is not None and words:
        if len(removed_indexes) / len(words) > max_removal_ratio:
            raise AIRetakeError(
                "AI proposed removing too much of the transcript."
            )
    return merged


def _candidate_payload(
    candidates: list[RetakeCandidate],
) -> list[dict[str, Any]]:
    return [
        {
            "candidate_id": candidate.candidate_id,
            "kind": candidate.kind,
            "start_word_index": candidate.word_range.start_index,
            "end_word_index": candidate.word_range.end_index,
            "text": candidate.text,
        }
        for candidate in candidates
    ]


def identify_ai_retake_ranges(
    words: list[WordTiming],
    api_key: str,
    *,
    model: str = OPENAI_MODEL,
    timeout: float = OPENAI_TIMEOUT_SECONDS,
) -> list[WordIndexRange]:
    """Ask OpenAI to select original word ranges that should be removed."""
    if not api_key.strip():
        raise AIRetakeError("OpenAI API key is required for AI retake detection.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise AIRetakeError(
            "The OpenAI package is not installed. Run pip install -r requirements.txt."
        ) from exc

    ordered_words = sorted(words, key=lambda word: (word.start, word.end))
    lines = build_script_lines(ordered_words)
    all_candidates = build_retake_candidates(ordered_words)
    selectable_candidates = [
        candidate for candidate in all_candidates if not candidate.auto_apply
    ]
    if not lines or not selectable_candidates:
        return []

    client = OpenAI(
        api_key=api_key.strip(),
        timeout=timeout,
        max_retries=OPENAI_MAX_RETRIES,
    )
    selected_candidates: list[RetakeCandidate] = []
    response_schema = _response_schema()

    for context_lines, core_start, core_end in _line_chunks(lines):
        batch_candidates = [
            candidate
            for candidate in selectable_candidates
            if core_start
            <= candidate.word_range.start_index
            <= core_end
        ]
        if not batch_candidates:
            continue

        lines_json = json.dumps(
            _indexed_lines(context_lines, ordered_words),
            ensure_ascii=False,
        )
        candidates_json = json.dumps(
            _candidate_payload(batch_candidates),
            ensure_ascii=False,
        )
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0,
                response_format=response_schema,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Review the original script and choose only "
                            "verified retake candidates. A candidate is a "
                            "possible cutoff, duplicate, repeated prefix, or "
                            "alternate complete take. For alternate takes, "
                            "remove the earlier version only when the later "
                            "version flows more naturally into the following "
                            "lines; keep both when uncertain. "
                            "Return candidate IDs only; never invent indexes "
                            "or ranges. Preserve complete coherent content, "
                            "especially unique facts, prices, numbers, URLs, "
                            "and offer details. Prefer keeping a candidate "
                            "when uncertain."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Review this script batch in its original order. "
                            "Choose only candidate IDs from the supplied list. "
                            "Neighboring lines are context. The app will "
                            "remove exactly the selected candidate ranges and "
                            "will not edit, rewrite, or reorder any remaining "
                            "words.\n\n"
                            "Script lines:\n"
                            f"{lines_json}\n\n"
                            "Bounded retake candidates:\n"
                            f"{candidates_json}"
                        ),
                    },
                ],
            )
        except Exception as exc:  # noqa: BLE001 - convert SDK errors for UI
            raise AIRetakeError(
                f"OpenAI request failed for candidate batch "
                f"{core_start}-{core_end}: {exc}"
            ) from exc

        choice = response.choices[0] if response.choices else None
        message = getattr(choice, "message", None)
        refusal = getattr(message, "refusal", None)
        if refusal:
            raise AIRetakeError(f"OpenAI refused the retake analysis: {refusal}")

        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise AIRetakeError("OpenAI returned no candidate selection.")

        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise AIRetakeError(
                "OpenAI returned invalid JSON for candidate selection."
            ) from exc

        selected_candidates.extend(
            parse_ai_candidate_ids(payload, batch_candidates)
        )

    return validate_ai_candidates(
        selected_candidates,
        ordered_words,
    )
