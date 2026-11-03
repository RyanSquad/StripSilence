"""Cut and concatenate video keep-intervals with ffmpeg."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from strip_silence.silence import TimeRange


class FFmpegNotFoundError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise FFmpegNotFoundError(
            "ffmpeg and ffprobe must be installed and available on PATH."
        )


def probe_duration(video_path: Path) -> float:
    """Return media duration in seconds via ffprobe."""
    require_ffmpeg()
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip() or result.stdout}")

    data = json.loads(result.stdout)
    duration = float(data.get("format", {}).get("duration", 0.0))
    if duration <= 0:
        raise RuntimeError(f"Could not determine duration for {video_path}")
    return duration


def _run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-y", *args]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown ffmpeg error"
        raise RuntimeError(f"ffmpeg failed: {detail}")


def strip_silence_from_video(
    video_path: Path,
    keep_intervals: list[TimeRange],
    output_path: Path,
) -> Path:
    """
    Extract keep intervals and concatenate into output_path.

    Uses short H.264/AAC re-encode for reliable A/V cuts on Windows.
    """
    require_ffmpeg()
    video_path = Path(video_path)
    output_path = Path(output_path)

    if not keep_intervals:
        raise ValueError("No speech intervals to keep; nothing to write.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(keep_intervals) == 1:
        interval = keep_intervals[0]
        duration = max(0.001, interval.end - interval.start)
        _run_ffmpeg(
            [
                "-ss",
                f"{interval.start:.3f}",
                "-i",
                str(video_path),
                "-t",
                f"{duration:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        return output_path

    with tempfile.TemporaryDirectory(prefix="stripsilence_") as tmp:
        tmp_dir = Path(tmp)
        segment_paths: list[Path] = []
        list_file = tmp_dir / "concat.txt"

        for index, interval in enumerate(keep_intervals):
            segment = tmp_dir / f"seg_{index:04d}.mp4"
            duration = max(0.001, interval.end - interval.start)
            _run_ffmpeg(
                [
                    "-ss",
                    f"{interval.start:.3f}",
                    "-i",
                    str(video_path),
                    "-t",
                    f"{duration:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-avoid_negative_ts",
                    "make_zero",
                    str(segment),
                ]
            )
            segment_paths.append(segment)

        # Concat demuxer needs forward-slash paths and escaped quotes.
        lines: list[str] = []
        for segment in segment_paths:
            escaped = segment.resolve().as_posix().replace("'", r"'\''")
            lines.append(f"file '{escaped}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        _run_ffmpeg(
            [
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )

    return output_path
