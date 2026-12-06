"""Detect and drop repeated takes / false starts from word timings."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from strip_silence.config import (
    DEFAULT_TRIGGER_PHRASE,
    REPEAT_COMPARE_WORD_WINDOW,
    REPEAT_MIN_PREFIX_WORDS,
    REPEAT_SHORT_COVERAGE,
    REPEAT_SIMILARITY_THRESHOLD,
    SPEECH_GAP_THRESHOLD,
)
from strip_silence.transcribe import WordTiming

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_token(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.casefold()
    text = _PUNCT_RE.sub("", text)
    return text.strip()


def tokenize_words(words: list[WordTiming]) -> list[str]:
    tokens: list[str] = []
    for word in words:
        token = normalize_token(word.text)
        if token:
            tokens.append(token)
    return tokens


@dataclass(frozen=True)
class WordIndexRange:
    """Inclusive word-index range to remove from a transcript."""

    start_index: int
    end_index: int


def merge_word_ranges(ranges: list[WordIndexRange]) -> list[WordIndexRange]:
    """Merge overlapping or adjacent inclusive word-index ranges."""
    if not ranges:
        return []

    ordered = sorted(ranges, key=lambda item: (item.start_index, item.end_index))
    merged: list[WordIndexRange] = [ordered[0]]
    for current in ordered[1:]:
        last = merged[-1]
        if current.start_index <= last.end_index + 1:
            merged[-1] = WordIndexRange(
                start_index=last.start_index,
                end_index=max(last.end_index, current.end_index),
            )
        else:
            merged.append(current)
    return merged


def filter_words_by_ranges(
    words: list[WordTiming],
    ranges: list[WordIndexRange],
) -> list[WordTiming]:
    """Return words outside the supplied inclusive index ranges."""
    if not ranges:
        return list(words)

    removed_indices = {
        index
        for word_range in merge_word_ranges(ranges)
        for index in range(word_range.start_index, word_range.end_index + 1)
    }
    return [word for index, word in enumerate(words) if index not in removed_indices]


def word_ranges_to_time_ranges(
    words: list[WordTiming],
    ranges: list[WordIndexRange],
) -> list[tuple[float, float]]:
    """Convert inclusive word-index ranges into timestamp ranges."""
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    return [
        (ordered[word_range.start_index].start, ordered[word_range.end_index].end)
        for word_range in merge_word_ranges(ranges)
        if 0 <= word_range.start_index <= word_range.end_index < len(ordered)
    ]


def _is_sentence_boundary(text: str) -> bool:
    return bool(re.search(r"""[.!?](?:["'”’)\]]*)$""", text.strip()))


def _sentence_start_index(
    words: list[WordTiming],
    trigger_start_index: int,
    gap_threshold: float,
) -> int:
    """Find the start of the partial sentence before a trigger phrase."""
    for index in range(trigger_start_index, 0, -1):
        previous = words[index - 1]
        current = words[index]
        if _is_sentence_boundary(previous.text):
            return index
        if current.start - previous.end > gap_threshold:
            return index
    return 0


def find_trigger_ranges(
    words: list[WordTiming],
    trigger_phrase: str = DEFAULT_TRIGGER_PHRASE,
    gap_threshold: float = SPEECH_GAP_THRESHOLD,
) -> list[WordIndexRange]:
    """
    Find phrases that remove the preceding partial sentence and the trigger.

    Matching is case-insensitive and ignores punctuation. A sentence boundary
    or a long speech gap limits how far backward the removal can reach.
    """
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    phrase_tokens = [
        token
        for token in (normalize_token(part) for part in trigger_phrase.split())
        if token
    ]
    if not ordered or not phrase_tokens:
        return []

    timed_tokens = [
        (index, normalize_token(word.text))
        for index, word in enumerate(ordered)
    ]
    timed_tokens = [
        (index, token) for index, token in timed_tokens if token
    ]

    matches: list[WordIndexRange] = []
    phrase_length = len(phrase_tokens)
    for token_index in range(len(timed_tokens) - phrase_length + 1):
        candidate = timed_tokens[token_index : token_index + phrase_length]
        if [token for _, token in candidate] != phrase_tokens:
            continue

        trigger_start_index = candidate[0][0]
        trigger_end_index = candidate[-1][0]
        matches.append(
            WordIndexRange(
                start_index=_sentence_start_index(
                    ordered,
                    trigger_start_index,
                    gap_threshold,
                ),
                end_index=trigger_end_index,
            )
        )

    return merge_word_ranges(matches)


def shared_prefix_length(a: list[str], b: list[str]) -> int:
    n = 0
    for left, right in zip(a, b):
        if left != right:
            break
        n += 1
    return n


def leading_similarity(a: list[str], b: list[str], window: int = REPEAT_COMPARE_WORD_WINDOW) -> float:
    if not a or not b:
        return 0.0
    left = a[:window]
    right = b[:window]
    return SequenceMatcher(None, left, right).ratio()


def is_retake(
    earlier_tokens: list[str],
    later_tokens: list[str],
    *,
    similarity_threshold: float = REPEAT_SIMILARITY_THRESHOLD,
    min_prefix_words: int = REPEAT_MIN_PREFIX_WORDS,
    short_coverage: float = REPEAT_SHORT_COVERAGE,
    window: int = REPEAT_COMPARE_WORD_WINDOW,
) -> bool:
    """True when later utterance looks like a restarted earlier statement."""
    if not earlier_tokens or not later_tokens:
        return False

    prefix = shared_prefix_length(earlier_tokens, later_tokens)
    ratio = leading_similarity(earlier_tokens, later_tokens, window=window)

    if prefix >= min_prefix_words:
        return True

    # Short false starts: most of A is restated at the start of B.
    if len(earlier_tokens) >= 2 and prefix >= max(2, int(round(len(earlier_tokens) * short_coverage))):
        return True

    if ratio >= similarity_threshold and min(len(earlier_tokens), len(later_tokens), window) >= 3:
        return True

    return False


@dataclass
class SpeechUtterance:
    start: float
    end: float
    words: list[WordTiming]

    @property
    def tokens(self) -> list[str]:
        return tokenize_words(self.words)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass(frozen=True)
class RepeatDropResult:
    words: list[WordTiming]
    dropped_utterances: int
    dropped_ranges: list[tuple[float, float]]


def group_speech_utterances(
    words: list[WordTiming],
    gap_threshold: float = SPEECH_GAP_THRESHOLD,
) -> list[SpeechUtterance]:
    if not words:
        return []

    ordered = sorted(words, key=lambda w: (w.start, w.end))
    utterances: list[SpeechUtterance] = []
    current: list[WordTiming] = [ordered[0]]

    for word in ordered[1:]:
        gap = word.start - current[-1].end
        if gap <= gap_threshold:
            current.append(word)
        else:
            utterances.append(
                SpeechUtterance(start=current[0].start, end=current[-1].end, words=list(current))
            )
            current = [word]

    utterances.append(
        SpeechUtterance(start=current[0].start, end=current[-1].end, words=list(current))
    )
    return utterances


def _trim_intra_utterance_restart(utterance: SpeechUtterance) -> tuple[SpeechUtterance, bool]:
    """
    If a single block restates its opening phrase mid-block, keep from the restart.

    Example word tokens: [today, we, talk, about, today, we, talk, about, x]
    """
    tokens = utterance.tokens
    words = utterance.words
    if len(tokens) < 8:
        return utterance, False

    # Align tokens back to word indices (skip empty normalized tokens).
    token_to_word: list[int] = []
    for index, word in enumerate(words):
        if normalize_token(word.text):
            token_to_word.append(index)

    n = len(tokens)
    max_phrase = min(REPEAT_COMPARE_WORD_WINDOW, n // 2)

    for phrase_len in range(max_phrase, REPEAT_MIN_PREFIX_WORDS - 1, -1):
        first = tokens[:phrase_len]
        # Search for a later copy of the opening phrase.
        for start in range(phrase_len, n - phrase_len + 1):
            candidate = tokens[start : start + phrase_len]
            prefix = shared_prefix_length(first, candidate)
            ratio = SequenceMatcher(None, first, candidate).ratio()
            if prefix >= phrase_len or (
                ratio >= REPEAT_SIMILARITY_THRESHOLD and prefix >= max(3, phrase_len // 2)
            ):
                word_index = token_to_word[start]
                kept_words = words[word_index:]
                if not kept_words:
                    return utterance, False
                trimmed = SpeechUtterance(
                    start=kept_words[0].start,
                    end=kept_words[-1].end,
                    words=kept_words,
                )
                return trimmed, True

    return utterance, False


def drop_repeated_takes(
    words: list[WordTiming],
    *,
    trigger_phrase: str = DEFAULT_TRIGGER_PHRASE,
    gap_threshold: float = SPEECH_GAP_THRESHOLD,
) -> RepeatDropResult:
    """
    Drop partial sentences ending with the configured deletion trigger.

    The trigger phrase is matched against timed words, and each match removes
    the current partial sentence plus the trigger phrase itself.
    """
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    ranges = find_trigger_ranges(
        ordered,
        trigger_phrase=trigger_phrase,
        gap_threshold=gap_threshold,
    )
    if not ranges:
        return RepeatDropResult(
            words=ordered,
            dropped_utterances=0,
            dropped_ranges=[],
        )

    return RepeatDropResult(
        words=filter_words_by_ranges(ordered, ranges),
        dropped_utterances=len(ranges),
        dropped_ranges=word_ranges_to_time_ranges(ordered, ranges),
    )
