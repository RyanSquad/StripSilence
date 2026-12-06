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


def _has_video_stream(media_path: Path) -> bool:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed: {result.stderr.strip() or result.stdout}"
        )
    return result.stdout.strip() == "video"


def _audio_encoding_args(media_path: Path) -> list[str]:
    suffix = media_path.suffix.lower()
    if suffix == ".avi":
        return ["-c:a", "libmp3lame", "-q:a", "2"]
    if suffix in {".mpg", ".mpeg"}:
        return ["-c:a", "mp2", "-b:a", "192k"]
    if suffix == ".wav":
        return ["-c:a", "pcm_s16le"]
    if suffix == ".mp3":
        return ["-c:a", "libmp3lame", "-q:a", "2"]
    if suffix == ".flac":
        return ["-c:a", "flac"]
    if suffix in {".ogg", ".oga"}:
        return ["-c:a", "libvorbis", "-q:a", "5"]
    if suffix == ".opus":
        return ["-c:a", "libopus", "-b:a", "128k"]
    if suffix == ".wma":
        return ["-c:a", "wmav2", "-b:a", "192k"]
    if suffix == ".webm":
        return ["-c:a", "libopus", "-b:a", "128k"]
    return ["-c:a", "aac", "-b:a", "192k"]


def _video_encoding_args(media_path: Path) -> list[str]:
    suffix = media_path.suffix.lower()
    if suffix == ".webm":
        return ["-c:v", "libvpx-vp9", "-crf", "32", "-b:v", "0"]
    if suffix == ".avi":
        return ["-c:v", "mpeg4", "-q:v", "3"]
    if suffix == ".wmv":
        return ["-c:v", "wmv2"]
    if suffix in {".mpg", ".mpeg"}:
        return ["-c:v", "mpeg2video"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]


def _encoding_args(media_path: Path, has_video: bool) -> list[str]:
    """Return codecs compatible with the input container and streams."""
    args = _video_encoding_args(media_path) if has_video else ["-vn"]
    return args + _audio_encoding_args(media_path)


def _audio_filter_args(audio_filter: str | None) -> list[str]:
    return ["-filter:a", audio_filter] if audio_filter else []


def _container_flags(media_path: Path) -> list[str]:
    if media_path.suffix.lower() in {".mp4", ".m4v", ".mov", ".m4a"}:
        return ["-movflags", "+faststart"]
    return []


def strip_silence_from_video(
    video_path: Path,
    keep_intervals: list[TimeRange],
    output_path: Path,
    audio_filter: str | None = None,
) -> Path:
    """
    Extract keep intervals and concatenate into output_path.

    Re-encodes with codecs compatible with the input container and preserves
    audio-only inputs as audio-only output.
    """
    require_ffmpeg()
    video_path = Path(video_path)
    output_path = Path(output_path)

    if not keep_intervals:
        raise ValueError("No speech intervals to keep; nothing to write.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    has_video = _has_video_stream(video_path)
    encoding_args = _encoding_args(output_path, has_video)
    container_flags = _container_flags(output_path)
    audio_filter_args = _audio_filter_args(audio_filter)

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
                *encoding_args,
                *audio_filter_args,
                *container_flags,
                str(output_path),
            ]
        )
        return output_path

    with tempfile.TemporaryDirectory(prefix="stripsilence_") as tmp:
        tmp_dir = Path(tmp)
        segment_paths: list[Path] = []
        list_file = tmp_dir / "concat.txt"
        segment_suffix = output_path.suffix or ".mkv"

        for index, interval in enumerate(keep_intervals):
            segment = tmp_dir / f"seg_{index:04d}{segment_suffix}"
            duration = max(0.001, interval.end - interval.start)
            _run_ffmpeg(
                [
                    "-ss",
                    f"{interval.start:.3f}",
                    "-i",
                    str(video_path),
                    "-t",
                    f"{duration:.3f}",
                    *encoding_args,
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

        if not audio_filter:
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
                    *container_flags,
                    str(output_path),
                ]
            )
        else:
            concatenated = tmp_dir / f"concatenated{segment_suffix}"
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
                    *container_flags,
                    str(concatenated),
                ]
            )
            final_encoding_args = (
                ["-c:v", "copy"] if has_video else ["-vn"]
            ) + _audio_encoding_args(output_path)
            _run_ffmpeg(
                [
                    "-i",
                    str(concatenated),
                    *final_encoding_args,
                    *audio_filter_args,
                    *container_flags,
                    str(output_path),
                ]
            )

    return output_path
