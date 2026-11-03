"""Detect and drop repeated takes / false starts from word timings."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from strip_silence.config import (
    REPEAT_COMPARE_WORD_WINDOW,
    REPEAT_MAX_GAP_SECONDS,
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
    gap_threshold: float = SPEECH_GAP_THRESHOLD,
    max_gap_seconds: float = REPEAT_MAX_GAP_SECONDS,
) -> RepeatDropResult:
    """
    Drop earlier utterances that look like false starts before a restart.

    Keeps the last take in a chain of similar back-to-back statements.
    """
    utterances = group_speech_utterances(words, gap_threshold=gap_threshold)
    if not utterances:
        return RepeatDropResult(words=[], dropped_utterances=0, dropped_ranges=[])

    cleaned: list[SpeechUtterance] = []
    dropped_ranges: list[tuple[float, float]] = []
    intra_drops = 0

    for utterance in utterances:
        trimmed, changed = _trim_intra_utterance_restart(utterance)
        if changed:
            dropped_ranges.append((utterance.start, trimmed.start))
            intra_drops += 1
        cleaned.append(trimmed)

    keep_flags = [True] * len(cleaned)

    # Walk pairs; mark earlier as drop when later is a retake. Chains collapse to last.
    for index in range(len(cleaned) - 1):
        earlier = cleaned[index]
        later = cleaned[index + 1]
        gap = later.start - earlier.end
        if gap < 0 or gap > max_gap_seconds:
            continue
        if is_retake(earlier.tokens, later.tokens):
            keep_flags[index] = False

    # If A~B and B~C, A and B are dropped; only C remains. Already handled by pairwise.

    kept_utterances = [u for u, keep in zip(cleaned, keep_flags) if keep]
    for utterance, keep in zip(cleaned, keep_flags):
        if not keep:
            dropped_ranges.append((utterance.start, utterance.end))

    dropped_count = keep_flags.count(False) + intra_drops
    kept_words = [word for utterance in kept_utterances for word in utterance.words]
    kept_words.sort(key=lambda w: (w.start, w.end))

    return RepeatDropResult(
        words=kept_words,
        dropped_utterances=dropped_count,
        dropped_ranges=dropped_ranges,
    )
