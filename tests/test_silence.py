import unittest

from strip_silence.silence import (
    TimeRange,
    build_keep_intervals,
    subtract_ranges,
)
from strip_silence.transcribe import WordTiming


class SilenceIntervalTests(unittest.TestCase):
    def test_final_speech_block_gets_minimum_ending_buffer(self) -> None:
        words = [
            WordTiming(text="first", start=1.0, end=1.2),
            WordTiming(text="last", start=3.0, end=3.2),
        ]

        result = build_keep_intervals(
            words,
            duration=10.0,
            pad_before=0.0,
            pad_after=0.25,
        )

        self.assertEqual(
            [TimeRange(start=1.0, end=1.45), TimeRange(start=3.0, end=4.7)],
            result.intervals,
        )

    def test_larger_pad_after_is_preserved_for_final_block(self) -> None:
        words = [WordTiming(text="last", start=3.0, end=3.2)]

        result = build_keep_intervals(
            words,
            duration=10.0,
            pad_before=0.0,
            pad_after=2.0,
        )

        self.assertEqual([TimeRange(start=3.0, end=5.2)], result.intervals)

    def test_removed_range_is_not_restored_by_padding(self) -> None:
        words = [
            WordTiming(text="before", start=1.0, end=1.2),
            WordTiming(text="after", start=1.4, end=1.6),
        ]

        result = build_keep_intervals(
            words,
            duration=10.0,
            pad_before=0.25,
            pad_after=0.25,
            excluded_ranges=[TimeRange(start=1.2, end=1.4)],
        )

        self.assertEqual(
            [TimeRange(start=0.75, end=1.2), TimeRange(start=1.4, end=3.1)],
            result.intervals,
        )

    def test_full_timeline_can_exclude_non_silence_ranges(self) -> None:
        result = subtract_ranges(
            [TimeRange(start=0.0, end=10.0)],
            [TimeRange(start=4.0, end=5.0)],
        )

        self.assertEqual(
            [TimeRange(start=0.0, end=4.0), TimeRange(start=5.0, end=10.0)],
            result,
        )


if __name__ == "__main__":
    unittest.main()
