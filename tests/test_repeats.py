import unittest

from strip_silence.repeats import (
    drop_repeated_takes,
    filter_words_by_ranges,
    find_trigger_ranges,
)
from strip_silence.transcribe import WordTiming


def make_words(texts: list[str], *, gap_after: float = 0.05) -> list[WordTiming]:
    words: list[WordTiming] = []
    cursor = 0.0
    for text in texts:
        start = cursor
        end = start + 0.2
        words.append(WordTiming(text=text, start=start, end=end))
        cursor = end + gap_after
    return words


class TriggerRemovalTests(unittest.TestCase):
    def test_removes_previous_sentence_and_trigger(self) -> None:
        words = make_words(
            ["Good", "take.", "This", "is", "bad", "delete", "last", "take."]
        )

        ranges = find_trigger_ranges(words)
        result = filter_words_by_ranges(words, ranges)

        self.assertEqual([(2, 7)], [(item.start_index, item.end_index) for item in ranges])
        self.assertEqual(["Good", "take."], [word.text for word in result])

    def test_matches_case_and_punctuation(self) -> None:
        words = make_words(["Keep.", "A", "bad", "DELETE,", "last", "take!"])

        result = drop_repeated_takes(words)

        self.assertEqual(["Keep."], [word.text for word in result.words])
        self.assertEqual(1, result.dropped_utterances)

    def test_trigger_at_new_speech_block_keeps_prior_block(self) -> None:
        words = make_words(["Keep", "this", "partial", "delete", "last", "take"])
        words[3] = WordTiming(text="delete", start=2.0, end=2.2)
        words[4] = WordTiming(text="last", start=2.25, end=2.45)
        words[5] = WordTiming(text="take", start=2.5, end=2.7)

        result = drop_repeated_takes(words)

        self.assertEqual(["Keep", "this", "partial"], [word.text for word in result.words])

    def test_no_trigger_preserves_all_words(self) -> None:
        words = make_words(["Nothing", "to", "remove."])

        result = drop_repeated_takes(words)

        self.assertEqual(words, result.words)
        self.assertEqual(0, result.dropped_utterances)

    def test_multiple_trigger_ranges_are_removed(self) -> None:
        words = make_words(
            [
                "First",
                "bad",
                "delete",
                "last",
                "take.",
                "Keep.",
                "Second",
                "bad",
                "delete",
                "last",
                "take.",
            ]
        )

        result = drop_repeated_takes(words)

        self.assertEqual(["Keep."], [word.text for word in result.words])
        self.assertEqual(2, result.dropped_utterances)


if __name__ == "__main__":
    unittest.main()
