"""Audio cleanup filters and optional AI artifact detection."""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from strip_silence.config import (
    AUDIO_AI_CHUNK_SECONDS,
    AUDIO_AI_MAX_REMOVAL_RATIO,
    AUDIO_AI_MODEL,
    AUDIO_LRA,
    AUDIO_LEVEL_TARGET_LUFS,
    AUDIO_TRUE_PEAK_DB,
    DEFAULT_GAIN_DB,
)
from strip_silence.silence import TimeRange
from strip_silence.transcribe import WordTiming


class AudioAIError(RuntimeError):
    """Raised when audio-AI analysis cannot return safe ranges."""


@dataclass(frozen=True)
class AudioCleanupSettings:
    leveling: bool = True
    local_cleanup: bool = True
    audio_ai: bool = True
    gain_db: float = DEFAULT_GAIN_DB


def build_audio_filter(settings: AudioCleanupSettings) -> str | None:
    """Build a conservative, ordered FFmpeg audio filter chain."""
    filters: list[str] = []
    if settings.local_cleanup:
        filters.extend(["adeclick", "deesser"])
    if settings.leveling:
        filters.append(
            "loudnorm="
            f"I={AUDIO_LEVEL_TARGET_LUFS}:"
            f"TP={AUDIO_TRUE_PEAK_DB}:"
            f"LRA={AUDIO_LRA}"
        )
    if settings.gain_db:
        filters.append(f"volume={settings.gain_db:g}dB")
    return ",".join(filters) or None


def _speech_overlaps(
    candidate: TimeRange,
    words: list[WordTiming],
) -> bool:
    return any(
        word.start < candidate.end and word.end > candidate.start
        for word in words
    )


def validate_audio_ranges(
    ranges: list[TimeRange],
    duration: float,
    words: list[WordTiming],
    *,
    max_removal_ratio: float = AUDIO_AI_MAX_REMOVAL_RATIO,
) -> list[TimeRange]:
    """Accept only short, non-speech, in-bounds artifact ranges."""
    if duration <= 0:
        return []
    validated: list[TimeRange] = []
    for candidate in ranges:
        clamped = candidate.clamped(duration)
        if clamped is None or _speech_overlaps(clamped, words):
            continue
        if clamped.end - clamped.start > 1.5:
            continue
        validated.append(clamped)

    ordered = sorted(validated, key=lambda item: (item.start, item.end))
    merged: list[TimeRange] = []
    for current in ordered:
        if merged and current.start <= merged[-1].end:
            merged[-1] = TimeRange(
                start=merged[-1].start,
                end=max(merged[-1].end, current.end),
            )
        else:
            merged.append(current)
    if sum(item.end - item.start for item in merged) / duration > max_removal_ratio:
        raise AudioAIError("Audio AI proposed removing too much audio.")
    return merged


def _extract_chunk(
    media_path: Path,
    output_path: Path,
    start: float,
    duration: float,
) -> None:
    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AudioAIError(
            f"Could not prepare audio for AI: "
            f"{result.stderr.strip() or result.stdout}"
        )


def _parse_ranges(content: str, offset: float) -> list[TimeRange]:
    try:
        payload: Any = json.loads(content)
    except json.JSONDecodeError as exc:
        raise AudioAIError("Audio AI returned invalid JSON.") from exc
    raw_ranges = payload.get("ranges") if isinstance(payload, dict) else None
    if not isinstance(raw_ranges, list):
        raise AudioAIError("Audio AI response is missing ranges.")

    parsed: list[TimeRange] = []
    for item in raw_ranges:
        if not isinstance(item, dict):
            raise AudioAIError("Audio AI returned an invalid range.")
        start = item.get("start")
        end = item.get("end")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or end <= start
        ):
            raise AudioAIError("Audio AI returned invalid range timestamps.")
        parsed.append(TimeRange(start=offset + float(start), end=offset + float(end)))
    return parsed


def identify_audio_artifact_ranges(
    media_path: Path,
    api_key: str,
    duration: float,
    words: list[WordTiming],
    *,
    model: str = AUDIO_AI_MODEL,
    chunk_seconds: float = AUDIO_AI_CHUNK_SECONDS,
) -> list[TimeRange]:
    """Ask an audio-capable model for safe, non-speech lip-smack ranges."""
    if not api_key.strip():
        raise AudioAIError("OpenAI API key is required for audio AI.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise AudioAIError(
            "The OpenAI package is not installed."
        ) from exc

    client = OpenAI(api_key=api_key.strip())
    ranges: list[TimeRange] = []
    with tempfile.TemporaryDirectory(prefix="stripsilence_audio_ai_") as directory:
        for start in range(0, max(1, int(duration + chunk_seconds - 1)), int(chunk_seconds)):
            chunk_start = float(start)
            chunk_duration = min(chunk_seconds, duration - chunk_start)
            if chunk_duration <= 0:
                break
            chunk_path = Path(directory) / f"chunk_{start:06d}.wav"
            _extract_chunk(media_path, chunk_path, chunk_start, chunk_duration)
            encoded = base64.b64encode(chunk_path.read_bytes()).decode("ascii")
            try:
                response = client.chat.completions.create(
                    model=model,
                    temperature=0,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Listen for brief, obvious non-speech lip smacks "
                                "or mouth clicks. Return JSON only as "
                                '{"ranges":[{"start":0.0,"end":0.0}]}. '
                                "Timestamps are seconds relative to this chunk. "
                                "Never mark spoken words, breaths, music, or silence."
                            ),
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        f"Analyze this {chunk_duration:.2f}-second "
                                        "audio chunk conservatively."
                                    ),
                                },
                                {
                                    "type": "input_audio",
                                    "input_audio": {
                                        "data": encoded,
                                        "format": "wav",
                                    },
                                },
                            ],
                        },
                    ],
                )
            except Exception as exc:  # noqa: BLE001 - fail closed in caller
                raise AudioAIError(
                    f"Audio AI request failed at {chunk_start:.1f}s: {exc}"
                ) from exc
            choice = response.choices[0] if response.choices else None
            content = getattr(getattr(choice, "message", None), "content", None)
            if not isinstance(content, str):
                raise AudioAIError("Audio AI returned no range analysis.")
            ranges.extend(_parse_ranges(content, chunk_start))

    return validate_audio_ranges(ranges, duration, words)
