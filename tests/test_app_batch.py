import tempfile
import unittest
from pathlib import Path

from strip_silence.app import default_output_directory, unique_media_paths


class BatchInputTests(unittest.TestCase):
    def test_unique_media_paths_preserves_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.wav"
            second = root / "second.wav"
            first.touch()
            second.touch()

            self.assertEqual(
                [first, second],
                unique_media_paths([first, first, second]),
            )

    def test_default_output_uses_first_media_parent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.wav"
            first.touch()

            self.assertEqual(
                Path(directory),
                default_output_directory([first], ""),
            )

    def test_selected_output_overrides_first_media_parent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.wav"
            first.touch()
            selected = Path(directory) / "output"

            self.assertEqual(
                selected,
                default_output_directory([first], str(selected)),
            )

    def test_empty_queue_has_no_implicit_input_directory(self) -> None:
        self.assertEqual(Path("."), default_output_directory([], ""))


if __name__ == "__main__":
    unittest.main()
