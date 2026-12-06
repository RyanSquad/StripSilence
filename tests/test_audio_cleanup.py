import unittest

from strip_silence.audio_cleanup import (
    AudioCleanupSettings,
    AudioAIError,
    build_audio_filter,
    validate_audio_ranges,
)
from strip_silence.config import (
    AUDIO_AI_DEFAULT,
    AUDIO_CLEANUP_DEFAULT,
    AUDIO_LEVELING_DEFAULT,
    CUT_SILENCE_DEFAULT,
    DEFAULT_GAIN_DB,
)
from strip_silence.silence import TimeRange
from strip_silence.transcribe import WordTiming


class AudioCleanupTests(unittest.TestCase):
    def test_audio_cleanup_defaults_are_enabled(self) -> None:
        self.assertTrue(AUDIO_LEVELING_DEFAULT)
        self.assertTrue(AUDIO_CLEANUP_DEFAULT)
        self.assertTrue(AUDIO_AI_DEFAULT)
        self.assertTrue(CUT_SILENCE_DEFAULT)
        self.assertEqual(-3.0, DEFAULT_GAIN_DB)

    def test_default_filter_order_levels_then_applies_gain(self) -> None:
        audio_filter = build_audio_filter(AudioCleanupSettings())

        self.assertEqual(
            (
                "adeclick,deesser,"
                "loudnorm=I=-16.0:TP=-1.5:LRA=11.0,"
                "volume=-3dB"
            ),
            audio_filter,
        )

    def test_gain_only_can_be_enabled(self) -> None:
        self.assertEqual(
            "volume=-3dB",
            build_audio_filter(
                AudioCleanupSettings(
                    leveling=False,
                    local_cleanup=False,
                    audio_ai=False,
                    gain_db=-3.0,
                )
            ),
        )

    def test_audio_ai_ranges_cannot_overlap_speech(self) -> None:
        words = [WordTiming("spoken", 1.0, 1.5)]

        ranges = validate_audio_ranges(
            [
                TimeRange(0.2, 0.4),
                TimeRange(1.2, 1.3),
            ],
            duration=10.0,
            words=words,
        )

        self.assertEqual([TimeRange(0.2, 0.4)], ranges)

    def test_audio_ai_removal_cap_fails_closed(self) -> None:
        with self.assertRaises(AudioAIError):
            validate_audio_ranges(
                [TimeRange(0.0, 0.6), TimeRange(1.0, 1.6)],
                duration=2.0,
                words=[],
                max_removal_ratio=0.25,
            )


if __name__ == "__main__":
    unittest.main()
