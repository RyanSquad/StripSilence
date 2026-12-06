import unittest
from pathlib import Path

from strip_silence.edit_video import (
    _container_flags,
    _encoding_args,
)


class MediaEncodingTests(unittest.TestCase):
    def test_audio_codecs_preserve_common_audio_containers(self) -> None:
        self.assertEqual(
            ["-vn", "-c:a", "pcm_s16le"],
            _encoding_args(Path("sample.wav"), has_video=False),
        )
        self.assertEqual(
            ["-vn", "-c:a", "libmp3lame", "-q:a", "2"],
            _encoding_args(Path("sample.mp3"), has_video=False),
        )
        self.assertIn(
            "flac",
            _encoding_args(Path("sample.flac"), has_video=False),
        )

    def test_video_codecs_match_webm_and_avi_containers(self) -> None:
        webm_args = _encoding_args(Path("sample.webm"), has_video=True)
        avi_args = _encoding_args(Path("sample.avi"), has_video=True)

        self.assertIn("libvpx-vp9", webm_args)
        self.assertIn("libopus", webm_args)
        self.assertIn("mpeg4", avi_args)
        self.assertIn("libmp3lame", avi_args)

    def test_faststart_is_only_used_for_mov_containers(self) -> None:
        self.assertEqual(
            ["-movflags", "+faststart"],
            _container_flags(Path("sample.mp4")),
        )
        self.assertEqual([], _container_flags(Path("sample.wav")))
        self.assertEqual([], _container_flags(Path("sample.webm")))


if __name__ == "__main__":
    unittest.main()
